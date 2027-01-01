import com.android.build.api.artifact.SingleArtifact
import java.util.Properties
import java.util.zip.GZIPOutputStream
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

// Where the backend is and the sign-in settings: android/config.properties (gitignored; written
// by bin/android-config, like ios/Config.xcconfig). Without it the app records and replays as
// usual but can't upload or sign in.
val config = Properties().apply {
    rootProject.file("config.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}
fun config(key: String): String = config.getProperty(key)?.trim() ?: ""

// The shared signing key, if android/keystore.properties (gitignored; written by
// bin/android-keystore) says where it is: README.md, "Signing". Without it, the debug key.
val keystore = Properties().apply {
    rootProject.file("keystore.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}

android {
    // the code's package (R, BuildConfig). The app's identity on phones and Play is
    // applicationId, which can never change once on Play; this can, any time.
    namespace = "io.github.danielkarp.trainfusion"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.marcia_pedals.trainfusion"
        minSdk = 29
        targetSdk = 36
        versionCode = 15
        // "-android": meta.json and Train Measurements say which app made them
        versionName = "0.1-android"
        buildConfigField("String", "API_HOST", "\"${config("API_HOST")}\"")
        buildConfigField("String", "IDENTITY_API_KEY", "\"${config("IDENTITY_API_KEY")}\"")
        buildConfigField("String", "GOOGLE_WEB_CLIENT_ID", "\"${config("GOOGLE_WEB_CLIENT_ID")}\"")
        buildConfigField("String", "SITE_HOST", "\"${config("SITE_HOST")}\"")
    }

    signingConfigs {
        if (keystore.getProperty("storeFile") != null) {
            create("release") {
                storeFile = rootProject.file(keystore.getProperty("storeFile"))
                storePassword = keystore.getProperty("storePassword")
                keyAlias = keystore.getProperty("keyAlias")
                keyPassword = keystore.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        debug {
            // with the shared key, so that anyone's builds install over each other's and sign in
            signingConfigs.findByName("release")?.let { signingConfig = it }
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // without a release key, signed with the debug key so that it installs (for testing only)
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        // the screenshot tests render the screens with Robolectric (README.md, "Tests")
        unitTests.isIncludeAndroidResources = true
    }

    lint {
        // The model's numbers are copied from ../ios at build time, not translated strings.
        disable += "MissingTranslation"
    }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

/**
 * The fitted model and the timetable: ../ios/TrainRecorder/model.json and gtfs.json, written
 * by `just ios-model`, shared by both apps.
 */
abstract class CopyModel : DefaultTask() {
    @get:InputFiles abstract val sources: ConfigurableFileCollection
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outputDir.get().asFile
        out.mkdirs()
        for (f in sources.files) f.copyTo(File(out, f.name), overwrite = true)
    }
}

val copyModel = tasks.register<CopyModel>("copyModel") {
    sources.from(
        rootProject.layout.projectDirectory.file("../ios/TrainRecorder/model.json"),
        rootProject.layout.projectDirectory.file("../ios/TrainRecorder/gtfs.json"),
    )
}

androidComponents {
    onVariants { variant -> variant.sources.assets?.addGeneratedSourceDirectory(copyModel, CopyModel::outputDir) }
}

/**
 * Keeps each release build's R8 mapping, which its crash reports need to be read (README.md,
 * "When it crashes"), outside the checkout: the next build overwrites the one in build/. Named
 * by version code and R8's map id, so builds with the same version code but different code
 * don't overwrite each other's.
 */
abstract class KeepMapping : DefaultTask() {
    @get:InputFile abstract val mapping: RegularFileProperty
    @get:Input abstract val versionCode: Property<Int>
    @get:Internal abstract val keepDir: DirectoryProperty

    @TaskAction
    fun keep() {
        val source = mapping.get().asFile
        val id = source.useLines { lines ->
            lines.takeWhile { it.startsWith("#") }.firstOrNull { it.startsWith("# pg_map_id: ") }
        }?.substringAfter(": ")?.trim()?.take(12) ?: error("no pg_map_id in $source")
        val dir = keepDir.get().asFile
        dir.mkdirs()
        val kept = File(dir, "${versionCode.get()}-$id.txt.gz")
        if (!kept.exists()) {
            val tmp = File.createTempFile("mapping", ".tmp", dir)
            GZIPOutputStream(tmp.outputStream()).use { out -> source.inputStream().use { it.copyTo(out) } }
            check(tmp.renameTo(kept)) { "couldn't write $kept" }
        }
        logger.lifecycle("mapping kept: $kept")
    }
}

// paths.SHARED, as the Python code has it
val sharedData = providers.environmentVariable("TRAIN_FUSION_SHARED").filter { it.isNotEmpty() }
    .orElse(providers.systemProperty("user.home").map { "$it/data/train-fusion" })

androidComponents {
    onVariants(selector().withBuildType("release")) { variant ->
        val keepMapping = tasks.register<KeepMapping>("keepReleaseMapping") {
            mapping.set(variant.artifacts.get(SingleArtifact.OBFUSCATION_MAPPING_FILE))
            versionCode.set(variant.outputs.single().versionCode)
            keepDir.set(layout.dir(sharedData.map { File(it, "android-mappings") }))
            outputs.upToDateWhen { false }  // the kept copy isn't an output: always check it's there
        }
        tasks.matching { it.name == "assembleRelease" || it.name == "bundleRelease" }
            .configureEach { finalizedBy(keepMapping) }
    }
}

dependencies {
    implementation(project(":core"))
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.process)
    implementation(libs.androidx.work.runtime)
    implementation(libs.androidx.credentials)
    implementation(libs.androidx.credentials.play.services)
    implementation(libs.googleid)
    implementation(libs.play.app.update)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    implementation(libs.compose.material.icons)
    implementation(libs.compose.ui.tooling.preview)
    debugImplementation(libs.compose.ui.tooling)
    testImplementation(libs.junit)
    testImplementation(libs.robolectric)
    testImplementation(platform(libs.compose.bom))
    testImplementation(libs.compose.ui.test.junit4)
    debugImplementation(libs.compose.ui.test.manifest)
}

package io.github.danielkarp.trainfusion.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.outlined.MicOff
import androidx.compose.material.icons.outlined.SystemUpdate
import androidx.compose.material.icons.outlined.Tram
import androidx.activity.compose.LocalActivity
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.unit.em
import io.github.danielkarp.trainfusion.recording.Recorder
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.SkipNext
import androidx.compose.material.icons.filled.SkipPrevious
import androidx.compose.material.icons.filled.StopCircle
import androidx.compose.material.icons.filled.Tram
import androidx.compose.material.icons.outlined.RadioButtonChecked
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import io.github.danielkarp.trainfusion.TrainFusionApp
import io.github.danielkarp.trainfusion.core.inference.InferenceEngine
import io.github.danielkarp.trainfusion.recording.SharedModel
import io.github.danielkarp.trainfusion.core.recording.RideInfo
import io.github.danielkarp.trainfusion.store.Recording
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Locale

/** Launch options for testing from a computer (adb; android/README.md), as the iOS app's launch arguments. */
data class LaunchArgs(
    val autoReplay: String? = null,
    val replaySpeed: String? = null,
    val dump: Boolean = false,
    val causal: Boolean = false,  // replay without the gyro's yaw rate (InferenceEngine.Options.causal)
    val exact: Boolean = false,  // replay without acceleration, yaw and heading (InferenceEngine.Options.exact)
    val replaySkips: String? = null,
    val tab: String? = null,  // "history" or "settings", for screenshots
    val askUpload: Boolean = false,
    val askShare: Boolean = false,
    val editRide: Boolean = false,
    val ride: String? = null,  // car,position,end
    val trip: String? = null,  // the trip override
    val editTrip: Boolean = false,  // the trip sheet open (StopsCard)
    val beliefTab: BeliefTab = BeliefTab.TRIP,  // the Measure screen's tab, for screenshots
    val account: Boolean = false,
    val record: Boolean = false,  // starts recording
    val openRide: Boolean = false,  // History: the newest ride's screen
    val rideSettings: Boolean = false,  // History: a ride's screen opens on Settings
    val elsewhere: Boolean = false,  // History: "Shared, not on this phone" open, and its newest ride's screen
)

enum class Tab { TRACK, RECORDINGS, SETTINGS }

/**
 * Three screens behind a tab bar. "Measure" shows what the model believes: about the
 * recording in progress, or about a recording being replayed. "History" lists the rides on
 * the phone; its replay buttons are the way into replay, and tapping the Measure tab again
 * is the way out. "Settings" has the settings and the account.
 */
@Composable
fun MainScreen(app: TrainFusionApp, args: LaunchArgs, tabRequest: Tab?, onTabHandled: () -> Unit) {
    var tab by rememberSaveable { mutableStateOf(Tab.TRACK) }
    val scope = rememberCoroutineScope()
    val recorder = app.recorder
    val store = app.store
    val replay = app.replay
    /** The sample ride's recording, while it's on the phone. */
    val sample = store.rides.firstOrNull { it.isSample }?.let { store.recordings[it.id] }

    LaunchedEffect(tabRequest) {
        if (tabRequest != null) { tab = tabRequest; onTabHandled() }
    }
    LaunchedEffect(Unit) {
        app.refresh()
        recorder.checkPermissions()
        autoReplay(app, args)
        when (args.tab) { "history" -> tab = Tab.RECORDINGS; "settings" -> tab = Tab.SETTINGS }
        if (args.askUpload) store.rides.firstOrNull()?.let { app.consent = UploadConsent(it.id, store.recordings[it.id]?.bytes ?: 0, afterRide = true) }
        if (args.autoReplay != null) tab = Tab.TRACK
    }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        app.refresh()
        recorder.checkPermissions()
        app.updates.refresh()
        store.resumeUploads()
        scope.launch {
            store.sharePendingMeasurements()
            store.syncSharing()
        }
    }
    LaunchedEffect(app.account.signIns) { if (app.account.signIns > 0) app.offerAfterSignIn() }

    Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f)) {
            when (tab) {
                Tab.TRACK -> TrackScreen(app, args, sample, onPlay = { replay.play(it) })
                Tab.RECORDINGS -> HistoryScreen(app, args, isRecording = recorder.isRecording, playing = replay.recording?.id,
                    onReplay = { recording -> replay.play(recording); tab = Tab.TRACK },
                    onStopPlayback = { replay.exit() },
                    onUpload = { ride -> app.consent = UploadConsent(ride.id, store.recordings[ride.id]?.bytes ?: 0, afterRide = false) })
                Tab.SETTINGS -> SettingsScreen(app, openAccount = args.account)
            }
        }
        NavigationBar {
            NavigationBarItem(selected = tab == Tab.TRACK, onClick = {
                // tapping Measure while already on it, in replay: back to recording mode
                if (tab == Tab.TRACK && replay.recording != null) replay.exit()
                tab = Tab.TRACK
            }, icon = { Icon(Icons.Filled.Tram, null) }, label = { Text("Measure") })
            NavigationBarItem(selected = tab == Tab.RECORDINGS, onClick = { tab = Tab.RECORDINGS },
                icon = { Icon(Icons.Filled.History, null) }, label = { Text("History") })
            NavigationBarItem(selected = tab == Tab.SETTINGS, onClick = { tab = Tab.SETTINGS },
                icon = { Icon(Icons.Filled.Settings, null) }, label = { Text("Settings") })
        }
    }

    app.consent?.let { request ->
        UploadConsentSheet(request, answer = { answer ->
            app.consent = null
            if (answer.stopAsking) app.settings.askToUpload = false
            store.decide(request.rideID, answer.upload, app.protecting)
        }, onDismiss = { app.consent = null })
    }
    if (app.unlinked != null) {
        AlertDialog(
            onDismissRequest = { app.unlinked = null },
            title = { Text("Link to your account?") },
            text = { Text("Link what this phone shared before you signed in?") },
            confirmButton = { TextButton(onClick = { app.unlinked = null; app.linkToAccount() }) { Text("Link") } },
            dismissButton = { TextButton(onClick = { app.unlinked = null }) { Text("Not now") } },
        )
    }
}

/**
 * For testing from a computer: --es autoreplay <recording id> [--es replayspeed <x>|max]
 * [--ez dump true] [--ez causal true | --ez exact true] [--es replayskips n,n,p]
 * (causal: without the gyro's yaw rate; exact: without acceleration, yaw and heading;
 * skips: next / previous stop, one every two seconds, to exercise the controls).
 */
private suspend fun autoReplay(app: TrainFusionApp, args: LaunchArgs) {
    val recording = args.autoReplay?.let { app.store.recordings[it] } ?: return
    args.replaySpeed?.let { app.replay.speed = it.toDoubleOrNull() ?: 0.0 }
    val options = when {
        args.exact -> InferenceEngine.Options.exact
        args.causal -> InferenceEngine.Options.causal
        else -> InferenceEngine.Options()
    }
    app.replay.play(recording, dump = args.dump, options = options)
    for (skip in args.replaySkips?.split(",").orEmpty()) {
        delay(2000)
        if (skip == "n") app.replay.nextStop() else app.replay.previousStop()
    }
}

/**
 * A thin header (the record button, with "Recording" and the time while recording; or
 * replay controls when a recording is being played back) over the model's beliefs, or,
 * with nothing going on, a word on how to start.
 */
@Composable
private fun TrackScreen(app: TrainFusionApp, args: LaunchArgs, sample: Recording?, onPlay: (Recording) -> Unit) {
    val recorder = app.recorder
    val replay = app.replay
    val units = Units(app.settings.metricUnits)
    var editingRide by remember { mutableStateOf(args.editRide) }
    /** The trip override while replaying (not saved: only a recording in progress keeps one). */
    var replayTrip by remember { mutableStateOf<Int?>(null) }
    LaunchedEffect(replay.recording?.id) { replayTrip = null }
    /** Asking about sharing Train Measurements, once the first recording has started. */
    var askingShare by remember { mutableStateOf(args.askShare) }

    // the microphone (and, on Android 13+, notifications: the one saying it's recording) before the first recording
    val permissions = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        app.settings.askedMicrophone = true
        app.scope.launch {  // (not the screen's scope: leaving the screen mustn't cancel it half way)
            recorder.start()
            // the first recording: ask while it runs (the answer applies when it ends)
            if (recorder.isRecording && !app.settings.askedShareMeasurements) askingShare = true
        }
    }
    fun record() {
        if (recorder.isRecording) {
            app.scope.launch { recorder.stop() }
        } else {
            val wanted = buildList {
                add(Manifest.permission.RECORD_AUDIO)
                if (Build.VERSION.SDK_INT >= 33) add(Manifest.permission.POST_NOTIFICATIONS)
            }
            permissions.launch(wanted.toTypedArray())
        }
    }

    LaunchedEffect(Unit) {
        // for screenshots from a computer: --es ride <car>,<position>,<end>, --es trip <trip> (the
        // override), --ez record true (starts recording); and --ez edittrip true (StopsCard)
        val parts = args.ride?.split(",")
        if (parts != null && parts.size == 3 && RideInfo.carProblem(parts[0]) == null) {
            val position = RideInfo.Position.entries.firstOrNull { it.raw == parts[1] }
            val end = RideInfo.End.of(parts[2])
            if (position != null && end != null) recorder.setRide(RideInfo(car = parts[0].toInt(), position = position, end = end))
        }
        args.trip?.takeIf { RideInfo.tripProblem(it) == null }?.let { recorder.setRide((recorder.ride ?: RideInfo()).copy(trip = it.toInt())) }
        if (args.record && !recorder.isRecording) record()
    }

    Column(Modifier.fillMaxSize().statusBarsPadding()) {
        Box(Modifier.padding(horizontal = 16.dp)) {
            val recording = replay.recording
            if (recording != null) ReplayHeader(app, recording) else RecordHeader(app, onRecord = { record() })
        }
        HorizontalDivider()
        val idle = replay.recording == null && !recorder.isRecording
        // what was refused, and what it means: not in replay, which needs no permission
        if (replay.recording == null && recorder.microphoneDenied) {
            PermissionBanner(Icons.Outlined.MicOff, "Microphone access is off, so rides can't be recorded.")
        }
        // (not while a recording starts or is being saved either: updating restarts the app)
        if (idle && !recorder.busy && app.updates.available) {
            val activity = LocalActivity.current
            UpdateBanner(onUpdate = { activity?.let(app.updates::start) })
        }
        // off a train, a way to see what the app does (nothing while the sample isn't on the phone)
        if (idle && sample != null) {
            FilledTonalButton(onClick = { onPlay(sample) }, enabled = !recorder.busy, shape = RoundedCornerShape(10.dp),
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp).padding(top = 8.dp)) {
                Icon(Icons.Filled.PlayArrow, null, tint = Palette.blue, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Not on train? Play sample ride", color = Palette.blue)
            }
        }
        if (idle) {
            Idle(recorder)
        } else {
            // (not scrolled as a whole: what scrolls is inside BeliefView, so the rest stays put)
            Column(
                Modifier.fillMaxSize().padding(start = 16.dp, end = 16.dp, top = 16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp), horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                if (replay.recording != null) {
                    val replayed = replay.recording?.let { app.store.ride(it.id) }  // its labels are shown
                    // (the model has been loaded, off this thread, once there is a belief)
                    val track = if (replay.store.belief == null) null else remember(replayed) {
                        SharedModel.get(app).getOrNull()?.let { replayed?.track(it.track) }
                    }
                    BeliefView(replay.store.belief, replay.recording?.started?.time, replay.store.message,
                        "Loading the recording…", units, replay.store.dial, args.beliefTab,
                        app.settings.rawSpectra, { app.settings.rawSpectra = it }, Modifier.weight(1f),
                        ride = replayed?.train?.let(RideInfo::of), wheelTimes = replayed?.wheelSeconds ?: emptyList(), track = track,
                        tripOverride = replayTrip, onSetTrip = { replayTrip = it }, editingTrip = args.editTrip)
                } else {
                    if (recorder.ride?.car == null) CarButton(onClick = { editingRide = true })
                    BeliefView(recorder.inference.belief, recorder.startedAt, recorder.inference.message, "Listening…", units,
                        recorder.inference.dial, args.beliefTab,
                        app.settings.rawSpectra, { app.settings.rawSpectra = it }, Modifier.weight(1f),
                        ride = recorder.ride, wheelTimes = recorder.wheelSeconds,
                        labelling = Labelling(editRide = { editingRide = true }, markWheel = { recorder.markWheel(it) },
                            deleteWheel = { recorder.deleteWheel(it) }),
                        tripOverride = recorder.ride?.trip, onSetTrip = { trip -> recorder.setRide((recorder.ride ?: RideInfo()).copy(trip = trip)) },
                        editingTrip = args.editTrip)
                    recorder.live.audio.error?.let { Text(it, fontSize = 13.sp, color = Palette.red) }
                }
                recorder.error?.let { Text(it, fontSize = 13.sp, color = Palette.red, textAlign = TextAlign.Center) }
            }
        }
    }

    if (editingRide) RideSheet(recorder.ride, onSave = { recorder.setRide(it) }, onDismiss = { editingRide = false })
    if (askingShare) {
        MeasurementsConsentSheet(answer = { answer ->
            when (answer) {
                MeasurementsAnswer.ALWAYS -> { app.settings.shareMeasurements = true; app.settings.askedShareMeasurements = true }
                MeasurementsAnswer.THIS_RIDE -> recorder.activeID?.let { app.settings.shareOnce(it) }  // asked again next time
                MeasurementsAnswer.NEVER -> { app.settings.shareMeasurements = false; app.settings.askedShareMeasurements = true }
            }
            askingShare = false
        }, onDismiss = { askingShare = false })  // swiping it away or tapping outside answers nothing: asked again next recording
    }
}

/** Nothing recording or playing: in the middle of the screen, how to start. */
@Composable
private fun ColumnScope.Idle(recorder: Recorder) {
    Column(Modifier.fillMaxWidth().weight(1f).padding(16.dp), verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Icon(Icons.Outlined.Tram, null, tint = Palette.tertiary, modifier = Modifier.size(72.dp))
        val style = MaterialTheme.typography.titleLarge.copy(color = Palette.secondary, fontWeight = FontWeight.Normal, textAlign = TextAlign.Center)
        if (recorder.starting || recorder.busy) {
            Text(if (recorder.starting) "Starting…" else "Saving…", style = style)
        } else {
            // the button's own symbol, not its colour: readable whatever colours one sees
            val symbol = mapOf("record" to InlineTextContent(Placeholder(1.1.em, 1.1.em, PlaceholderVerticalAlign.TextCenter)) {
                Icon(Icons.Outlined.RadioButtonChecked, null, tint = Palette.secondary, modifier = Modifier.fillMaxSize())
            })
            Text(buildAnnotatedString { append("Tap "); appendInlineContent("record", "⦿"); append(" to start.") },
                style = style, inlineContent = symbol, modifier = Modifier.semantics { contentDescription = "Tap the record button to start." })
        }
        recorder.error?.let { Text(it, fontSize = 13.sp, color = Palette.red, textAlign = TextAlign.Center) }
    }
}

/** A permission that was refused: what that means, and Open Settings (the app's own page, where its switches are). */
@Composable
private fun PermissionBanner(icon: ImageVector, text: String) {
    val context = LocalContext.current
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp).padding(top = 8.dp)
        .background(Palette.orange.copy(alpha = 0.12f), RoundedCornerShape(12.dp)).padding(12.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Icon(icon, null, tint = Palette.orange, modifier = Modifier.size(20.dp))
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(text, fontSize = 15.sp)
            Text("Open Settings", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = Palette.blue,
                modifier = Modifier.clickable {
                    context.startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", context.packageName, null)))
                })
        }
    }
}

/** Google Play has a newer version of the app. */
@Composable
private fun UpdateBanner(onUpdate: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp).padding(top = 8.dp)
        .background(Palette.blue.copy(alpha = 0.12f), RoundedCornerShape(12.dp)).padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Icon(Icons.Outlined.SystemUpdate, null, tint = Palette.blue, modifier = Modifier.size(20.dp))
        Text("Update available", fontSize = 15.sp, modifier = Modifier.weight(1f))
        Button(onClick = onUpdate, shape = RoundedCornerShape(10.dp)) { Text("Update") }
    }
}

/**
 * The first row while recording, until a car is saved: tap to enter it. After that the Label
 * tab shows it, with a way back here.
 */
@Composable
private fun CarButton(onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Palette.card).clickable(onClick = onClick)
        .padding(horizontal = 12.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Enter car number", fontSize = 15.sp, color = Palette.blue, maxLines = 1, modifier = Modifier.weight(1f))
        Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null, tint = Palette.tertiary, modifier = Modifier.size(20.dp))
    }
}

@Composable
private fun RecordHeader(app: TrainFusionApp, onRecord: () -> Unit) {
    val recorder = app.recorder
    Row(Modifier.fillMaxWidth().height(52.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        val started = recorder.startedAt
        if (recorder.stopping) {  // smoothing the ride, and saving what it inferred
            Box(Modifier.size(8.dp).background(Palette.gray2, CircleShape))
            Text("Saving…", fontSize = 15.sp, fontWeight = FontWeight.Medium, color = Palette.secondary)
        } else if (recorder.isRecording && started != null) {
            Box(Modifier.size(8.dp).background(Palette.red, CircleShape))
            Text("Recording", fontSize = 15.sp, fontWeight = FontWeight.Medium)
            ElapsedTimer(started)
        } else {
            Box(Modifier.size(8.dp).background(Palette.gray2, CircleShape))
            Text("Not recording", fontSize = 15.sp, fontWeight = FontWeight.Medium, color = Palette.secondary)
            Text("00:00", fontSize = 15.sp, style = TextStyle(fontFeatureSettings = "tnum"), color = Palette.secondary)
        }
        Spacer(Modifier.weight(1f))
        IconButton(onClick = onRecord, enabled = !recorder.busy) {
            Icon(if (recorder.isRecording) Icons.Filled.StopCircle else Icons.Outlined.RadioButtonChecked,
                contentDescription = if (recorder.isRecording) "Stop recording" else "Start recording",
                tint = Palette.red, modifier = Modifier.size(34.dp))
        }
    }
}

/** Time since `startedMillis`, ticking: 00:07, 12:34, 1:02:03 (the same width from the start: the idle header shows 00:00). */
@Composable
private fun ElapsedTimer(startedMillis: Long) {
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(startedMillis) {
        while (true) { now = System.currentTimeMillis(); delay(1000 - now % 1000) }
    }
    val s = ((now - startedMillis) / 1000).coerceAtLeast(0)
    Text(if (s >= 3600) String.format(Locale.US, "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60) else String.format(Locale.US, "%02d:%02d", s / 60, s % 60),
        fontSize = 15.sp, style = TextStyle(fontFeatureSettings = "tnum"), color = Palette.secondary)
}

@Composable
private fun ReplayHeader(app: TrainFusionApp, recording: Recording) {
    val replay = app.replay
    val total = (recording.duration ?: 0.0).toInt()
    fun clock(s: Int) = String.format(Locale.US, "%d:%02d", s / 60, s % 60)
    var menu by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("${clock(replay.position)} / ${clock(total)}", fontSize = 13.sp, style = TextStyle(fontFeatureSettings = "tnum"))
            Spacer(Modifier.weight(1f))
            Text(recording.started?.let { SimpleDateFormat("MMM d, h:mm a", Locale.getDefault()).format(it) } ?: recording.id,
                fontSize = 13.sp, color = Palette.secondary, maxLines = 1)
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            IconButton(onClick = { replay.previousStop() }) { Icon(Icons.Filled.SkipPrevious, "Previous stop") }
            IconButton(onClick = { replay.toggle() }) { Icon(if (replay.playing) Icons.Filled.Pause else Icons.Filled.PlayArrow, if (replay.playing) "Pause" else "Play") }
            IconButton(onClick = { replay.nextStop() }) { Icon(Icons.Filled.SkipNext, "Next stop") }
            Spacer(Modifier.weight(1f))
            Box {
                TextButton(onClick = { menu = true }) {
                    Text(if (replay.speed > 0) "${replay.speed.toInt()}×" else "max", fontSize = 17.sp, style = TextStyle(fontFeatureSettings = "tnum"))
                }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    for (s in listOf(1.0, 4.0, 16.0, 64.0, 0.0)) {
                        DropdownMenuItem(text = { Text(if (s > 0) "${s.toInt()}×" else "max") }, onClick = { replay.speed = s; menu = false })
                    }
                }
            }
        }
    }
}

/**
 * Car number and where in the car. Save refuses a bad number; Clear forgets what was saved.
 * (The trip override, set in the trip sheet, is kept as it is.)
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun RideSheet(ride: RideInfo?, onSave: (RideInfo?) -> Unit, onDismiss: () -> Unit) {
    val state = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = state, containerColor = Palette.background) {
        RideSheetContent(ride, onSave, onDismiss)
    }
}

/** The car sheet's content (apart from the sheet, for screenshots). */
@Composable
internal fun RideSheetContent(saved: RideInfo?, onSave: (RideInfo?) -> Unit, onDismiss: () -> Unit) {
    var car by remember { mutableStateOf(saved?.car?.toString() ?: "") }
    var position by remember { mutableStateOf(saved?.position ?: RideInfo.Position.UNSPECIFIED) }
    var end by remember { mutableStateOf(saved?.end ?: RideInfo.End.UNSPECIFIED) }
    var problem by remember { mutableStateOf<String?>(null) }
    val carFocus = remember { FocusRequester() }
    fun save() {
        val c = car.trim()
        problem = RideInfo.carProblem(c)
        if (problem == null) {
            onSave(RideInfo(saved?.trip, c.toInt(), position, end))
            onDismiss()
        }
    }
    Column(Modifier.padding(horizontal = 20.dp).padding(bottom = 16.dp).navigationBarsPadding().imePadding(), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = onDismiss) { Text("Cancel") }
            Text("This car", fontWeight = FontWeight.SemiBold, fontSize = 17.sp, textAlign = TextAlign.Center, modifier = Modifier.weight(1f))
            TextButton(onClick = { save() }) { Text("Save", fontWeight = FontWeight.SemiBold) }
        }
        OutlinedTextField(car, { car = it }, label = { Text("Car number") }, placeholder = { Text("312") }, singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.fillMaxWidth().focusRequester(carFocus))
        problem?.let { Text(it, color = Palette.red, fontSize = 13.sp) }
        Text("Level", fontSize = 13.sp, color = Palette.secondary)
        Segments(RideInfo.Position.entries, position, { position = it }, { it == position || RideInfo.fits(it, end) }) {
            if (it == RideInfo.Position.UNSPECIFIED) "Unset" else it.raw.replaceFirstChar { c -> c.uppercase() }
        }
        Text("Side of car", fontSize = 13.sp, color = Palette.secondary)
        // (shorter than End.label: "Northern side" doesn't fit a segment)
        Segments(RideInfo.End.entries, end, { end = it }, { it == end || RideInfo.fits(position, it) }) {
            when (it) {
                RideInfo.End.UNSPECIFIED -> "Unset"
                RideInfo.End.NORTH -> "North"
                RideInfo.End.MIDDLE -> "Middle"
                RideInfo.End.SOUTH -> "South"
            }
        }
        if (saved?.car != null) {
            TextButton(onClick = { onSave(RideInfo(trip = saved.trip)); onDismiss() }, modifier = Modifier.fillMaxWidth()) { Text("Clear", color = Palette.red) }
        }
    }
    LaunchedEffect(Unit) { if (car.isEmpty()) runCatching { carFocus.requestFocus() } }
}

/** A choice of one of `all`, as segments; those not `enabled` are greyed out and can't be chosen. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun <T> Segments(all: List<T>, selected: T, onSelect: (T) -> Unit, enabled: (T) -> Boolean, label: (T) -> String) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        all.forEachIndexed { i, x ->
            SegmentedButton(selected = selected == x, onClick = { onSelect(x) }, shape = SegmentedButtonDefaults.itemShape(i, all.size), icon = {},
                enabled = enabled(x)) {
                Text(label(x), maxLines = 1, fontSize = 13.sp)
            }
        }
    }
}

package io.github.danielkarp.trainfusion.platform

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.google.android.play.core.appupdate.AppUpdateInfo
import com.google.android.play.core.appupdate.AppUpdateManager
import com.google.android.play.core.appupdate.AppUpdateManagerFactory
import com.google.android.play.core.appupdate.AppUpdateOptions
import com.google.android.play.core.install.model.ActivityResult
import com.google.android.play.core.install.model.AppUpdateType
import com.google.android.play.core.install.model.UpdateAvailability

/**
 * Whether Google Play has a newer version of the app, and updating to it. Play only answers for
 * a copy it installed itself: on any other (adb, a downloaded APK) there's never an update.
 */
class AppUpdates(context: Context, private val manager: AppUpdateManager = AppUpdateManagerFactory.create(context)) {
    private var info by mutableStateOf<AppUpdateInfo?>(null)
    val available: Boolean get() = info != null

    /** Asks Play again. If it can't say (offline, not installed by Play), what's known stays. */
    fun refresh() {
        manager.appUpdateInfo.addOnSuccessListener { latest ->
            info = latest.takeIf {
                it.updateAvailability() == UpdateAvailability.UPDATE_AVAILABLE ||
                    // started, then left before it finished: starting it again carries on
                    it.updateAvailability() == UpdateAvailability.DEVELOPER_TRIGGERED_UPDATE_IN_PROGRESS
            }
        }
    }

    /**
     * Play's own full-screen update, which restarts the app when it's done; or, if that can't
     * run, the app's page in the Play Store.
     */
    fun start(activity: Activity) {
        val update = info ?: return
        if (!update.isUpdateTypeAllowed(AppUpdateType.IMMEDIATE)) return openStore(activity)
        manager.startUpdateFlow(update, activity, AppUpdateOptions.defaultOptions(AppUpdateType.IMMEDIATE))
            .addOnSuccessListener { result ->
                if (result == ActivityResult.RESULT_IN_APP_UPDATE_FAILED) openStore(activity)
                refresh()  // an AppUpdateInfo starts only one update
            }
            .addOnFailureListener { openStore(activity); refresh() }
    }

    private fun openStore(activity: Activity) {
        val id = activity.packageName
        try {
            activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("market://details?id=$id")).setPackage("com.android.vending"))
        } catch (_: ActivityNotFoundException) {
            runCatching { activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://play.google.com/store/apps/details?id=$id"))) }
        }
    }
}

package io.github.danielkarp.trainfusion.ui

import android.text.format.DateFormat
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.danielkarp.trainfusion.core.inference.Track
import io.github.danielkarp.trainfusion.core.recording.RideInfo
import io.github.danielkarp.trainfusion.platform.AndroidClock
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * How the Labels tab changes a recording in progress. A playback has none: its labels are only
 * shown. `markWheel`: the wheels started or stopped at this uptime; `deleteWheel`: the index in
 * wheelTimes.
 */
class Labelling(val editRide: () -> Unit, val markWheel: (Double) -> Unit, val deleteWheel: (Int) -> Unit)

/**
 * What the rider says about the ride: the car, and when the wheels started or stopped turning (a
 * button to tap as they do, over a table of the times tapped, newest first, each with the station
 * nearest to where the train was) (ios/TrainRecorder/LabelTab.swift). `wheelTimes`: seconds into the recording, in
 * order; `track`: what says which station each was nearest to.
 */
@Composable
internal fun LabelTab(start: Long?, ride: RideInfo?, wheelTimes: List<Double>, track: Track?, labelling: Labelling?, modifier: Modifier) {
    val context = LocalContext.current
    // clock times to the millisecond, in 12 or 24 hours as the phone is set
    val clock = remember(context) {
        SimpleDateFormat(if (DateFormat.is24HourFormat(context)) "HH:mm:ss.SSS" else "h:mm:ss.SSS a", Locale.getDefault())
    }
    fun time(t: Double) = if (start == null) String.format(Locale.US, "%.3f s", t) else clock.format(Date(start + Math.round(t * 1000)))
    fun station(t: Double) = track?.nearestStation(t) ?: "–"
    /** The one being deleted, once confirmed: its index in wheelTimes. */
    var deleting by remember { mutableStateOf<Int?>(null) }

    Column(modifier, verticalArrangement = Arrangement.spacedBy(8.dp)) {
        CarRow(ride, labelling?.editRide)
        // (not in what scrolls: a scrolling column holds presses back for a moment)
        if (labelling != null) WheelButton(labelling.markWheel)
        Column(Modifier.padding(horizontal = 4.dp)) {
            Row(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
                Text("wheel start/stop", fontSize = 15.sp, color = Palette.secondary, modifier = Modifier.weight(1f))
                Text("closest station", fontSize = 15.sp, color = Palette.secondary, modifier = Modifier.weight(1f))
                if (labelling != null) Spacer(Modifier.width(48.dp))
            }
            HorizontalDivider(color = Palette.separator, thickness = 0.5.dp)
            Column(Modifier.verticalScroll(rememberScrollState())) {
                if (wheelTimes.isEmpty()) Text("None marked", fontSize = 15.sp, color = Palette.secondary, modifier = Modifier.padding(vertical = 12.dp))
                for (i in wheelTimes.indices.reversed()) {
                    Row(Modifier.fillMaxWidth().height(48.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(time(wheelTimes[i]), fontSize = 15.sp, style = Mono, maxLines = 1, modifier = Modifier.weight(1f))
                        FitText(station(wheelTimes[i]), 15.sp, Modifier.weight(1f), minScale = 0.7f, weight = FontWeight.SemiBold)
                        if (labelling != null) {
                            IconButton(onClick = { deleting = i }) {
                                Icon(Icons.Outlined.Delete, "Delete ${time(wheelTimes[i])}", tint = Palette.red, modifier = Modifier.size(22.dp))
                            }
                        }
                    }
                    HorizontalDivider(color = Palette.separator, thickness = 0.5.dp)
                }
            }
        }
    }
    val i = deleting
    if (i != null && i in wheelTimes.indices && labelling != null) {
        Confirm("Delete this wheel start/stop?", "${time(wheelTimes[i])} · ${station(wheelTimes[i])}", "Delete",
            onConfirm = { labelling.deleteWheel(i) }, onDismiss = { deleting = null })
    }
}

/** The car typed in and where in it, on one line, and Edit (the sheet that asked for it). */
@Composable
private fun CarRow(ride: RideInfo?, onEdit: (() -> Unit)?) {
    Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(start = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        val car = ride?.car
        if (car != null) {
            Text(listOfNotNull(car.toString(), ride.position.takeIf { it != RideInfo.Position.UNSPECIFIED }?.raw?.replaceFirstChar { it.uppercase() },
                ride.end.label).joinToString(" · "), style = Mono, modifier = Modifier.weight(1f))
        } else {
            Text("No car entered", color = Palette.secondary, modifier = Modifier.weight(1f))
        }
        if (onEdit != null) TextButton(onClick = onEdit) { Text(if (car == null) "Enter" else "Edit") }
    }
}

/** The time given is when the finger came down, not when it was lifted. */
@Composable
private fun WheelButton(onTap: (Double) -> Unit) {
    val interactions = remember { MutableInteractionSource() }
    var pressed by remember { mutableStateOf<Double?>(null) }
    LaunchedEffect(interactions) {
        interactions.interactions.collect { if (it is PressInteraction.Press) pressed = AndroidClock.uptime() }
    }
    Button(
        onClick = {
            val now = AndroidClock.uptime()
            // (TalkBack taps without pressing: then a press remembered is an old one, let go elsewhere)
            onTap(pressed?.takeIf { now - it < 5 } ?: now)
            pressed = null
        },
        modifier = Modifier.fillMaxWidth().height(64.dp), interactionSource = interactions, shape = RoundedCornerShape(14.dp),
        colors = ButtonDefaults.buttonColors(containerColor = Palette.blue, contentColor = Color.White),
    ) { Text("Wheel start/stop", fontSize = 20.sp, fontWeight = FontWeight.SemiBold) }
}

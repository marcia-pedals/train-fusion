package io.github.danielkarp.trainfusion.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.DoorFront
import androidx.compose.material.icons.filled.DoorSliding
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.danielkarp.trainfusion.core.inference.StopInstance
import java.util.Locale
import kotlin.math.max

private enum class StopIcon(val image: ImageVector, val label: String) {
    OPENING(Icons.Filled.DoorSliding, "Doors opening"),
    CLOSING(Icons.Filled.DoorFront, "Doors closing"),
    SCHEDULED(Icons.Filled.Schedule, "Scheduled departure");

    val color: Color
        @Composable get() = when (this) {
            OPENING -> Palette.green
            CLOSING -> Palette.orange
            SCHEDULED -> Palette.secondary
        }
}

/** A tick on the bar, `t` s after the stop's start, and the icon under it. */
private class StopMark(val t: Double, val icon: StopIcon? = null)

/** What a [StopWidget] draws, in seconds since the stop's start. */
private class StopPicture(instance: StopInstance, now: Double, scheduled: Double?) {
    class Span(val from: Double, val to: Double, val chime: StopIcon)

    val elapsed = max((instance.end ?: now) - instance.start, 0.0)
    /** Null if the trip should have left before the stop's start. */
    private val due = scheduled?.let { it - instance.start }?.takeIf { it >= 0 }
    /** The time the bar's whole width stands for: it only grows once the stop outlasts it. */
    val width = maxOf(60.0, (due ?: 0.0) + 15, elapsed)

    val marks: List<StopMark> = buildList {
        add(StopMark(0.0))
        for (e in instance.events) {
            val t = e.t - instance.start
            when (e.kind) {
                StopInstance.Kind.WHEEL_STOP, StopInstance.Kind.WHEEL_START -> if (t > 0) add(StopMark(t))
                StopInstance.Kind.OPEN_START -> add(StopMark(t, StopIcon.OPENING))
                StopInstance.Kind.CLOSE_START -> add(StopMark(t, StopIcon.CLOSING))
                StopInstance.Kind.OPEN_END, StopInstance.Kind.CLOSE_END -> {}
            }
        }
        if (due != null) add(StopMark(due, StopIcon.SCHEDULED))
    }.sortedBy { it.t }

    /** From each chime's start to its end, or so far. */
    val spans: List<Span> = instance.events.mapIndexedNotNull { i, e ->
        if (!e.kind.isChime) return@mapIndexedNotNull null
        val opening = e.kind == StopInstance.Kind.OPEN_START
        val ending = if (opening) StopInstance.Kind.OPEN_END else StopInstance.Kind.CLOSE_END
        val to = instance.events.drop(i + 1).firstOrNull { it.kind == ending }?.t ?: (instance.start + elapsed)
        Span(e.t - instance.start, to - instance.start, if (opening) StopIcon.OPENING else StopIcon.CLOSING)
    }
}

private val BAR_INSET = 8.dp
private val ICON_GAP = 17.dp  // between two icons' middles, at least

/**
 * A stop at a station as it unfolds (docs/stop-timeline.md), in the place and the size of the
 * Trip tab's line between two stations (StationBar): the station's name; a bar of time from the
 * wheels stopping, with a tick where the wheels stopped or started, where the doors' chimes
 * began (their icons under the ticks, and the bar coloured while they sounded) and at the
 * scheduled departure (a clock under it); and how long the train has stood
 * (ios/TrainRecorder/StopWidget.swift).
 *
 * In the instance's time: `now`, how far it is known (for one that hasn't ended), and
 * `scheduled`, when the trip is scheduled to leave.
 */
@Composable
internal fun StopWidget(name: String, instance: StopInstance, now: Double, scheduled: Double?) {
    val picture = StopPicture(instance, now, scheduled)
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(Modifier.fillMaxWidth().height(NAME_HEIGHT)) {
            FitText(name, 15.sp, Modifier.fillMaxWidth(), weight = FontWeight.SemiBold, minScale = 0.6f)
        }
        // the bar and the icons under it share a column, the time beside the bar
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            BoxWithConstraints(Modifier.weight(1f).height(28.dp + 4.dp + DISTANCE_HEIGHT)) {
                val total = maxWidth
                fun x(t: Double): Dp = BAR_INSET + (total - BAR_INSET * 2) * (t / picture.width).coerceIn(0.0, 1.0).toFloat()
                val track = Palette.gray4
                val stood = Palette.teal
                val tick = LocalContentColor.current
                val spans = picture.spans.map { it to it.chime.color }
                Canvas(Modifier.fillMaxWidth().height(28.dp)) {
                    val y = size.height / 2
                    fun bar(from: Dp, to: Dp, height: Dp, color: Color, round: Boolean) {
                        val h = height.toPx()
                        drawRoundRect(color, Offset(from.toPx(), y - h / 2), Size((to - from).toPx(), h), CornerRadius(if (round) h / 2 else 0f))
                    }
                    bar(x(0.0), x(picture.width), 6.dp, track, round = true)
                    bar(x(0.0), x(picture.elapsed), 6.dp, stood, round = true)
                    for ((s, color) in spans) bar(x(s.from), maxOf(x(s.to), x(s.from) + 2.dp), 10.dp, color, round = false)
                    for (m in picture.marks) bar(x(m.t) - 1.dp, x(m.t) + 1.dp, 18.dp, tick, round = true)
                }
                for ((icon, at) in icons(picture.marks, ::x, total)) {
                    Box(Modifier.offset(x = at - ICON_GAP / 2, y = 28.dp + 4.dp).size(ICON_GAP, DISTANCE_HEIGHT), contentAlignment = Alignment.Center) {
                        Icon(icon.image, contentDescription = icon.label, tint = icon.color, modifier = Modifier.size(16.dp))
                    }
                }
            }
            Box(Modifier.height(28.dp), contentAlignment = Alignment.Center) {
                val s = picture.elapsed.toInt()
                Text(String.format(Locale.US, "%d:%02d", s / 60, s % 60), fontSize = 15.sp, fontWeight = FontWeight.SemiBold, style = Mono,
                    maxLines = 1, softWrap = false)
            }
        }
    }
}

/** The marks' icons and where they go: under their ticks, moved apart where they would overlap. */
private fun icons(marks: List<StopMark>, x: (Double) -> Dp, total: Dp): List<Pair<StopIcon, Dp>> {
    val out = marks.mapNotNull { m -> m.icon?.let { it to x(m.t) } }.toMutableList()
    for (i in 1 until out.size) out[i] = out[i].first to maxOf(out[i].second, out[i - 1].second + ICON_GAP)
    var limit = total - ICON_GAP / 2
    for (i in out.indices.reversed()) {
        out[i] = out[i].first to minOf(out[i].second, limit)
        limit = out[i].second - ICON_GAP
    }
    return out
}

/** A stop's widget on its own, behind its row in the stops table. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun StopSheet(name: String, instance: StopInstance, now: Double, scheduled: Double?, onDismiss: () -> Unit) {
    val state = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = state, containerColor = Palette.groupedBackground) {
        StopSheetContent(name, instance, now, scheduled, onDismiss)
    }
}

/** The stop sheet's content (apart from the sheet, for screenshots). */
@Composable
internal fun StopSheetContent(name: String, instance: StopInstance, now: Double, scheduled: Double?, onDismiss: () -> Unit) {
    Column(Modifier.navigationBarsPadding().padding(bottom = 24.dp)) {
        Row(Modifier.padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.width(80.dp))
            Text("Stop", fontWeight = FontWeight.SemiBold, fontSize = 17.sp, textAlign = TextAlign.Center, modifier = Modifier.weight(1f))
            TextButton(onClick = onDismiss, modifier = Modifier.width(80.dp)) { Text("Done", fontWeight = FontWeight.SemiBold) }
        }
        Box(Modifier.padding(horizontal = 20.dp, vertical = 8.dp)) { StopWidget(name, instance, now, scheduled) }
    }
}

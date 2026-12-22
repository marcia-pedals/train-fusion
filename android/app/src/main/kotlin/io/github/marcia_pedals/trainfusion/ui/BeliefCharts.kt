package io.github.marcia_pedals.trainfusion.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Compress
import androidx.compose.material.icons.filled.DoorFront
import androidx.compose.material.icons.filled.DoorSliding
import androidx.compose.material.icons.filled.East
import androidx.compose.material.icons.filled.Expand
import androidx.compose.material.icons.filled.NorthEast
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.SouthEast
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.marcia_pedals.trainfusion.core.inference.Belief
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// The charts of the Sensors and Belief tabs: the filter's marginals (its states and its
// speed), the level measurements, and the line spectra the combs read
// (ios/TrainRecorder/BeliefCharts.swift).

/** A card's title line: what it shows, and on the right a short note. */
@Composable
private fun ChartHeader(title: String, note: String? = null, modifier: Modifier = Modifier, trailing: @Composable RowScope.() -> Unit = {}) {
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(title, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = Palette.secondary)
        Spacer(Modifier.weight(1f))
        if (note != null) Text(note, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = Palette.secondary, style = Mono)
        trailing()
    }
}

@Composable
private fun WaitingText(text: String, height: androidx.compose.ui.unit.Dp) {
    Box(Modifier.fillMaxWidth().height(height), contentAlignment = Alignment.CenterStart) {
        Text(text, fontSize = 15.sp, color = Palette.secondary)
    }
}

// MARK: Belief tab

private class ChartState(val name: String, val icon: ImageVector, val rotated: Boolean, val p: Double, val color: Color)

/**
 * P(state): the stop cycle's five states, then the three ways of moving, one vertical bar each
 * on a fixed scale of 0 to 1, with the state's icon under it.
 */
@Composable
fun StatesChart(belief: Belief) {
    val m = belief.modeP
    val r = belief.regimeP
    val states = if (m.size != 6 || r.size != 3) emptyList() else listOf(
        ChartState("Stopped", Icons.Filled.Pause, false, m[1], Palette.teal),
        ChartState("Doors opening", Icons.Filled.Expand, true, m[2], Palette.green),  // (on its side: arrows out from a line)
        ChartState("Doors open", Icons.Filled.DoorSliding, false, m[3], Palette.green),
        ChartState("Doors closing", Icons.Filled.Compress, true, m[4], Palette.orange),  // (arrows in to a line)
        ChartState("Doors closed", Icons.Filled.DoorFront, false, m[5], Palette.teal),
        ChartState("Accelerating", Icons.Filled.NorthEast, false, m[0] * r[2], Palette.green),
        ChartState("Cruising", Icons.Filled.East, false, m[0] * r[1], Palette.blue),
        ChartState("Braking", Icons.Filled.SouthEast, false, m[0] * r[0], Palette.red),
    )
    Card {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            ChartHeader("State")
            if (states.isEmpty()) {
                WaitingText("Waiting for the first second…", 150.dp)
            } else {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    states.forEachIndexed { k, state ->
                        if (k == 5) {  // standing | moving
                            Box(Modifier.padding(horizontal = 2.dp).width(0.5.dp).height(120.dp).background(Palette.separator))
                        }
                        StateColumn(state)
                    }
                }
            }
        }
    }
}

@Composable
private fun RowScope.StateColumn(state: ChartState) {
    val track = Palette.gray5
    Column(
        Modifier.weight(1f).clearAndSetSemantics {
            contentDescription = "${state.name}, ${String.format(Locale.US, "%.0f percent", state.p * 100)}"
        },
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Canvas(Modifier.width(14.dp).height(100.dp)) {
            val radius = CornerRadius(4.dp.toPx())
            drawRoundRect(track, cornerRadius = radius)
            val h = size.height * min(max(state.p, 0.0), 1.0).toFloat()
            if (h > 0) drawRoundRect(state.color, Offset(0f, size.height - h), Size(size.width, h), radius)
        }
        Box(Modifier.height(20.dp), contentAlignment = Alignment.Center) {
            Icon(state.icon, contentDescription = null, tint = state.color,
                modifier = Modifier.size(16.dp).let { if (state.rotated) it.rotate(90f) else it })
        }
    }
}

/**
 * P(speed), at the filter's own resolution (`speedStep`); standing is the bar at 0, in teal.
 * On a fixed scale of 0 to 1, a faint line at each half (unlabelled).
 */
@Composable
fun SpeedChart(belief: Belief, units: Units) {
    val p = belief.speedP
    val maxV = belief.speedStep * max(p.size - 1, 1)
    val grid = Palette.secondary.copy(alpha = Palette.secondary.alpha * 0.15f)
    val baseColor = Palette.secondary.copy(alpha = Palette.secondary.alpha * 0.4f)
    val teal = Palette.teal
    val blue = Palette.blue
    Card {
        Column(Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "Speed belief" }, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            ChartHeader("Speed")
            if (p.isEmpty()) {
                WaitingText("Waiting for the first second…", 110.dp)
            } else {
                Canvas(Modifier.fillMaxWidth().height(110.dp)) {
                    val w = size.width / p.size
                    val plot = size.height - 1  // over the baseline
                    for (level in listOf(0.5f, 1f)) {
                        val y = plot * (1 - level)
                        drawLine(grid, Offset(0f, y), Offset(size.width, y), 0.5.dp.toPx())
                    }
                    drawLine(baseColor, Offset(0f, size.height - 0.5f), Offset(size.width, size.height - 0.5f), 1.dp.toPx())
                    for ((k, x) in p.withIndex()) {
                        if (x <= 0) continue
                        val h = min(x, 1.0).toFloat() * plot
                        if (h < 0.5f) continue
                        drawRect(if (k == 0) teal else blue, Offset(k * w, size.height - 1 - h), Size(max(w - 0.5f, 1f), h))
                    }
                }
                SpeedAxis(units, maxV)
            }
        }
    }
}

/** Tick labels under the bars, every 20 mph or km/h. */
@Composable
private fun SpeedAxis(u: Units, maxV: Double) {
    val measurer = rememberTextMeasurer()
    val color = Palette.secondary
    Canvas(Modifier.fillMaxWidth().height(28.dp)) {
        val maxShown = u.speed(maxV)
        val style = TextStyle(fontSize = 11.sp, color = color, fontFeatureSettings = "tnum")
        var s = 0.0
        while (s <= maxShown) {
            val x = (size.width * (s / maxShown)).toFloat()
            label(measurer, "${s.toInt()}", style, Offset(min(max(x, 6.dp.toPx()), size.width - 10.dp.toPx()), 7.dp.toPx()), Alignment.Center)
            s += 20
        }
        label(measurer, u.speedName, style, Offset(size.width - 12.dp.toPx(), 21.dp.toPx()), Alignment.Center)
    }
}

/** Text drawn with its centre (Alignment.Center) or its right edge's middle (Alignment.CenterEnd) at `at`. */
private fun DrawScope.label(measurer: TextMeasurer, text: String, style: TextStyle, at: Offset, align: Alignment) {
    val layout = measurer.measure(text, style)
    val w = layout.size.width.toFloat()
    val h = layout.size.height.toFloat()
    val x = if (align == Alignment.CenterEnd) at.x - w else at.x - w / 2
    drawText(layout, topLeft = Offset(x, at.y - h / 2))
}

// MARK: Sensors tab

/**
 * The latest second's level measurements as vertical bars (filled up to the reading), each
 * with a line where the belief expects it and a band of one sd about that line. A bar the
 * filter didn't weigh this second is greyed out (the vibration level counts only while the
 * phone rests; the rumble only once its offset has locked on, and then has no expectation
 * before that).
 */
@Composable
fun LevelBars(levels: List<Belief.Level>, modifier: Modifier = Modifier) {
    Row(modifier, verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        for (l in levels) {
            Column(
                Modifier.weight(1f).fillMaxHeight().alpha(if (l.used) 1f else 0.4f),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                FitText(l.name, 11.sp, minScale = 0.7f, weight = FontWeight.Medium, color = Palette.secondary)
                LevelBar(l, Modifier.weight(1f))
                Text(String.format(Locale.US, "%.0f", l.x), fontSize = 11.sp, color = Palette.secondary, style = Mono)
            }
        }
    }
}

@Composable
private fun LevelBar(l: Belief.Level, modifier: Modifier) {
    val track = Palette.gray5
    val blue = Palette.blue
    val orange = Palette.orange
    Canvas(modifier.width(18.dp)) {
        val h = size.height
        fun y(db: Double): Float {
            val f = (db - l.range.start) / (l.range.endInclusive - l.range.start)
            return h * (1 - min(max(f, 0.0), 1.0).toFloat())
        }
        val radius = CornerRadius(4.dp.toPx())
        drawRoundRect(track, cornerRadius = radius)
        val top = y(l.x)
        if (h - top > 0) drawRoundRect(blue, Offset(0f, top), Size(size.width, h - top), radius)
        val e = l.expected
        if (e != null) {
            // one sd either side of the expectation, then the expectation itself
            val y0 = y(e + l.sd)
            val y1 = y(e - l.sd)
            val band = max(y1 - y0, 1f)
            drawRect(orange.copy(alpha = 0.25f), Offset(0f, (y0 + y1) / 2 - band / 2), Size(size.width, band))
            drawLine(orange, Offset(-3.dp.toPx(), y(e)), Offset(size.width + 3.dp.toPx(), y(e)), 2.5.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 3.dp.toPx())))  // (dashed like the combs' lines)
        }
    }
}

/** The width left of a spectrum's plot for its dB labels. */
private val GUTTER = 28.dp

/**
 * A line spectrum the filter read (dB over the floor, the steady lines taken out; or with
 * `raw`, the power spectrum it was made from), drawn in bins of `pool` of its own, with a
 * dashed line where its comb expects each of its lines at the speed believed for the second
 * the spectrum describes (none while the train more likely stands there). The x axis runs to
 * where the comb's lines can reach.
 *
 * `unused`: what it says when the spectrum wasn't weighed; `pool`: bins of the spectrum drawn
 * as one (their maximum, so peaks stay as tall).
 */
@Composable
fun CombChart(title: String, spectrum: Belief.Spectrum?, maxHz: Double, tickHz: Double, unused: String, pool: Int, raw: Boolean) {
    val note = if (spectrum != null && !spectrum.used) unused else null  // (standing shows as no lines)
    Card {
        Column(Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "$title spectrum" }, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            if (note != null) ChartHeader(title, note) else ChartHeader(title) { Legend() }
            if (spectrum != null) {
                SpectrumPlot(spectrum, maxHz, pool, raw)
                HzAxis(maxHz, tickHz)
            } else {
                Box(Modifier.fillMaxWidth().height(136.dp), contentAlignment = Alignment.Center) {
                    Text("Waiting for the first spectrum…", fontSize = 15.sp, color = Palette.secondary)
                }
            }
        }
    }
}

@Composable
private fun SpectrumPlot(s: Belief.Spectrum, maxHz: Double, pool: Int, raw: Boolean) {
    val measurer = rememberTextMeasurer()
    val secondary = Palette.secondary
    val blue = Palette.blue
    val orange = Palette.orange
    Canvas(Modifier.fillMaxWidth().height(120.dp).clipToBounds()) {
        val n = minOf(s.db.size, s.raw.size, (maxHz / s.hzPerBin).toInt() + 1)
        val width = pool * s.hzPerBin  // Hz per drawn bin
        val db = if (raw) s.raw else s.db
        val bins = (0 until n step pool).map { i -> (i until min(i + pool, n)).maxOf { db[it] }.toDouble() }
        if (bins.isEmpty()) return@Canvas
        // the scale, out to whole steps: cleaned, from 0 to at least 12 dB, else the tallest
        // peak shown; raw, the bins shown. A gridline and a label at every step.
        val lo = if (raw) bins.min() else 0.0
        val hi = if (raw) bins.max() else max(12.0, bins.max())
        val step = if (raw) (if (hi - lo > 60) 20.0 else 10.0) else (if (hi > 36) 12.0 else 6.0)
        val bottom = floor(lo / step) * step
        val top = max(ceil(hi / step) * step, bottom + step)
        val gutter = GUTTER.toPx()
        val w = size.width - gutter  // the plot, right of the labels
        fun x(hz: Double) = gutter + w * (hz / maxHz).toFloat()
        fun y(v: Double) = size.height * (1 - min(max((v - bottom) / (top - bottom), 0.0), 1.0).toFloat())
        val labelStyle = TextStyle(fontSize = 11.sp, color = secondary, fontFeatureSettings = "tnum")
        var v = bottom
        while (v <= top + 1e-9) {
            if (v > bottom) drawLine(secondary.copy(alpha = secondary.alpha * 0.15f), Offset(gutter, y(v)), Offset(size.width, y(v)), 0.5.dp.toPx())
            label(measurer, "${v.toInt()}", labelStyle, Offset(gutter - 4.dp.toPx(), min(max(y(v), 6.dp.toPx()), size.height - 6.dp.toPx())), Alignment.CenterEnd)
            v += step
        }
        // the spectrum, one bar per drawn bin (each centred on its first bin's frequency)
        val barColor = blue.copy(alpha = if (s.used) 1f else 0.35f)
        for ((k, b) in bins.withIndex()) {
            if (b <= bottom) continue
            val x0 = x(k * width - s.hzPerBin / 2)
            val x1 = x((k + 1) * width - s.hzPerBin / 2)
            drawRect(barColor, Offset(x0, y(b)), Size(max(x1 - x0, 1f), size.height - y(b)))
        }
        // where the comb expects the lines at the filter's speed
        if (s.used && s.moving >= 0.5) {
            for (hz in s.lines) {
                if (hz > maxHz) continue
                drawLine(orange, Offset(x(hz), 0f), Offset(x(hz), size.height), 1.5.dp.toPx(),
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 3.dp.toPx())))
            }
        }
        // baseline
        drawLine(secondary.copy(alpha = secondary.alpha * 0.4f), Offset(gutter, size.height - 0.5f), Offset(size.width, size.height - 0.5f), 1.dp.toPx())
    }
}

/** What the dashed orange lines are: the filter's. */
@Composable
private fun Legend() {
    val orange = Palette.orange
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Canvas(Modifier.width(14.dp).height(8.dp)) {
            drawLine(orange, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), 2.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 3.dp.toPx())))
        }
        Text("filter", fontSize = 11.sp, color = Palette.secondary)
    }
}

@Composable
private fun HzAxis(maxHz: Double, tickHz: Double) {
    val measurer = rememberTextMeasurer()
    val color = Palette.secondary
    Canvas(Modifier.fillMaxWidth().height(16.dp).padding(start = GUTTER)) {
        val style = TextStyle(fontSize = 11.sp, color = color, fontFeatureSettings = "tnum")
        val ticks = (0..(maxHz / tickHz).roundToInt()).map { it * tickHz }.filter { it <= maxHz + 1e-9 }
        for (hz in ticks) {
            val x = (size.width * (hz / maxHz)).toFloat()
            val text = if (hz + tickHz > maxHz) "${hz.toInt()} Hz" else "${hz.toInt()}"
            label(measurer, text, style, Offset(min(max(x, 6.dp.toPx()), size.width - 18.dp.toPx()), 8.dp.toPx()), Alignment.Center)
        }
    }
}

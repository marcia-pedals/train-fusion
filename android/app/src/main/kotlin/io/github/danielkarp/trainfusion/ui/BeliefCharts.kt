package io.github.danielkarp.trainfusion.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Compress
import androidx.compose.material.icons.filled.DoorFront
import androidx.compose.material.icons.filled.DoorSliding
import androidx.compose.material.icons.filled.Expand
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.rotate
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.lerp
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
import io.github.danielkarp.trainfusion.core.inference.Belief
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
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

/** Shared perceptual heatmap palette: card track -> blue -> purple -> pink -> orange. */
private class HeatmapStops(val track: Color, val blue: Color, val purple: Color, val pink: Color, val orange: Color) {
    fun color(intensity: Double): Color {
        val x = min(max(intensity, 0.0), 1.0).toFloat()
        if (x <= 0.002f) return track
        return when {
            x < 0.28f -> lerp(track, blue, x / 0.28f)
            x < 0.55f -> lerp(blue, purple, (x - 0.28f) / 0.27f)
            x < 0.80f -> lerp(purple, pink, (x - 0.55f) / 0.25f)
            else -> lerp(pink, orange, (x - 0.80f) / 0.20f)
        }
    }
}

@Composable
private fun heatmapStops() = HeatmapStops(Palette.gray5, Palette.blue, Palette.purple, Palette.pink, Palette.orange)

private class DiscreteState(val name: String, val icon: ImageVector, val rotated: Boolean, val p: Double, val color: Color)

private const val DISCRETE_FRACTION = 0.24f
private val HEATMAP_GAP = 6.dp
private val HEATMAP_HEIGHT = 24.dp

/**
 * P(state) and P(speed) on one horizontal axis as a colored heatmap row: the four discrete
 * standing states on the left (opening, open, closing, closed) and all moving speeds on the
 * right, with their icons and speed ticks directly under the row.
 */
@Composable
fun StateSpeedChart(belief: Belief, units: Units) {
    val m = belief.modeP
    val p = belief.speedP
    val movingCount = max(p.size - 1, 0)
    val states = if (m.size < 5) emptyList() else {
        val closed = m[1] + if (m.size > 5) m[5] else 0.0
        listOf(
            DiscreteState("Doors opening", Icons.Filled.Expand, true, m[2], Palette.green),
            DiscreteState("Doors open", Icons.Filled.DoorSliding, false, m[3], Palette.green),
            DiscreteState("Doors closing", Icons.Filled.Compress, true, m[4], Palette.orange),
            DiscreteState("Doors closed", Icons.Filled.DoorFront, false, closed, Palette.teal),
        )
    }
    val maxV = belief.speedStep * max(movingCount, 1)
    val stops = heatmapStops()
    val cardBg = Palette.card
    val secondary = Palette.secondary
    val axisColor = secondary.copy(alpha = secondary.alpha * 0.4f)
    val measurer = rememberTextMeasurer()

    Card {
        Column(
            Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "State and speed belief" },
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            ChartHeader("State & speed", units.speedName)
            if (states.isEmpty() || movingCount == 0) {
                WaitingText("Waiting for the first second…", 52.dp)
            } else {
                Column(Modifier.fillMaxWidth()) {
                    // Heatmap row: left strip (4 discrete states) + gap + right strip (moving speeds)
                    Row(Modifier.fillMaxWidth().height(HEATMAP_HEIGHT), horizontalArrangement = Arrangement.spacedBy(HEATMAP_GAP)) {
                        Canvas(Modifier.weight(DISCRETE_FRACTION).fillMaxHeight().clip(RoundedCornerShape(5.dp))) {
                            val cw = size.width / states.size
                            for ((k, st) in states.withIndex()) {
                                val intensity = min(max(st.p, 0.0), 1.0).pow(0.55)
                                drawRect(stops.color(intensity), Offset(k * cw, 0f), Size(cw + 0.5f, size.height))
                                if (k > 0) {
                                    drawLine(cardBg.copy(alpha = 0.6f), Offset(k * cw, 0f), Offset(k * cw, size.height), 1.dp.toPx())
                                }
                            }
                        }
                        Canvas(Modifier.weight(1f - DISCRETE_FRACTION).fillMaxHeight().clip(RoundedCornerShape(5.dp))) {
                            drawRect(stops.color(0.0))
                            val dv = max(belief.speedStep, 1e-6)
                            val bw = size.width / movingCount
                            for (j in 0 until movingCount) {
                                val prob = p[j + 1]
                                if (prob <= 1e-5) continue
                                val density = prob / dv
                                val intensity = min(max(density * 2.0, 0.0), 1.0).pow(0.55)
                                drawRect(stops.color(intensity), Offset(j * bw, 0f), Size(bw + 0.5f, size.height))
                            }
                        }
                    }

                    // Unified axis directly under the heatmap row
                    BoxWithConstraints(Modifier.fillMaxWidth().height(24.dp)) {
                        val totalW = maxWidth
                        val usableW = totalW - HEATMAP_GAP
                        val discW = usableW * DISCRETE_FRACTION
                        val speedX = discW + HEATMAP_GAP
                        val speedW = usableW * (1f - DISCRETE_FRACTION)
                        val maxShown = units.speed(maxV)

                        Canvas(Modifier.fillMaxWidth().fillMaxHeight()) {
                            val discPx = discW.toPx()
                            val speedXPx = speedX.toPx()
                            val speedWPx = speedW.toPx()
                            val yBase = 1.5.dp.toPx()
                            val yTick = 5.dp.toPx()
                            drawLine(axisColor, Offset(0f, yBase), Offset(discPx, yBase), 1.dp.toPx())
                            drawLine(axisColor, Offset(speedXPx, yBase), Offset(size.width, yBase), 1.dp.toPx())
                            val style = TextStyle(fontSize = 11.sp, color = secondary, fontFeatureSettings = "tnum")
                            var s = 0.0
                            while (s <= maxShown + 1e-9) {
                                val x = speedXPx + (speedWPx * (s / maxShown)).toFloat()
                                drawLine(axisColor, Offset(x, yBase), Offset(x, yTick), 1.dp.toPx())
                                label(measurer, "${s.toInt()}", style,
                                    Offset(min(max(x, speedXPx + 4.dp.toPx()), size.width - 10.dp.toPx()), 14.dp.toPx()), Alignment.Center)
                                s += 20.0
                            }
                        }

                        // Discrete state icons centered under their cells
                        val cellW = discW / states.size
                        for ((k, st) in states.withIndex()) {
                            val alpha = (0.45 + 0.55 * min(st.p * 4.0, 1.0)).toFloat()
                            Box(
                                Modifier.offset(x = cellW * k, y = 6.dp).width(cellW).height(16.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Icon(
                                    st.icon, contentDescription = null, tint = st.color.copy(alpha = alpha),
                                    modifier = Modifier.size(13.dp).let { if (st.rotated) it.rotate(90f) else it },
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

private const val TRAIN_CARS = 7

/**
 * P(position along the train) from the 1 Hz particle filter: a colored heatmap row across
 * the 7-car consist (Rear -> Middle -> Front) with car boundaries on the axis below.
 */
@Composable
fun TrainPositionChart(belief: Belief) {
    val hist = belief.trainPositionP
    val stops = heatmapStops()
    val cardBg = Palette.card
    val secondary = Palette.secondary
    val axisColor = secondary.copy(alpha = secondary.alpha * 0.4f)

    Card {
        Column(
            Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "Position along train belief" },
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            ChartHeader("Position along train")
            if (hist.isEmpty()) {
                WaitingText("Waiting for the first stop…", 44.dp)
            } else {
                Column(Modifier.fillMaxWidth()) {
                    Canvas(Modifier.fillMaxWidth().height(HEATMAP_HEIGHT).clip(RoundedCornerShape(5.dp))) {
                        drawRect(stops.color(0.0))
                        val n = hist.size
                        val bw = size.width / n
                        for ((k, prob) in hist.withIndex()) {
                            // Scaled relative to uniform: 1x uniform -> gentle blue, 7x (1-car lock) -> hot peak
                            val ratio = prob * n
                            val intensity = min(max(ratio / TRAIN_CARS, 0.0), 1.0).pow(0.6)
                            drawRect(stops.color(intensity), Offset(k * bw, 0f), Size(bw + 0.5f, size.height))
                        }
                        for (c in 1 until TRAIN_CARS) {
                            val x = size.width * c / TRAIN_CARS
                            drawLine(cardBg.copy(alpha = 0.45f), Offset(x, 0f), Offset(x, size.height), 1.dp.toPx())
                        }
                    }
                    Box(Modifier.fillMaxWidth().height(22.dp)) {
                        Canvas(Modifier.fillMaxWidth().height(6.dp)) {
                            val yBase = 1.5.dp.toPx()
                            val yTick = 5.dp.toPx()
                            drawLine(axisColor, Offset(0f, yBase), Offset(size.width, yBase), 1.dp.toPx())
                            for (c in 0..TRAIN_CARS) {
                                val x = (size.width * c / TRAIN_CARS).coerceIn(0.5.dp.toPx(), size.width - 0.5.dp.toPx())
                                drawLine(axisColor, Offset(x, yBase), Offset(x, yTick), 1.dp.toPx())
                            }
                        }
                        Row(Modifier.fillMaxWidth().padding(top = 7.dp)) {
                            Text("Rear", fontSize = 11.sp, color = secondary)
                            Spacer(Modifier.weight(1f))
                            Text("Middle", fontSize = 11.sp, color = secondary)
                            Spacer(Modifier.weight(1f))
                            Text("Front", fontSize = 11.sp, color = secondary)
                        }
                    }
                }
            }
        }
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

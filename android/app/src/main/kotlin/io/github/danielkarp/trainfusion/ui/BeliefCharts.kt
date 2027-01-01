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
import androidx.compose.material3.LocalContentColor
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
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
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

/** The heatmap rows' colours: from the bars' grey track to blue. */
private class HeatmapColors(val track: Color, val blue: Color) {
    fun color(intensity: Double): Color = lerp(track, blue, intensity.coerceIn(0.0, 1.0).toFloat())

    /** Evenly spaced bins' intensities across the canvas, blended from each bin's middle to the next's. */
    fun brush(intensities: List<Double>): Brush = Brush.horizontalGradient(
        *Array(intensities.size) { (it + 0.5f) / intensities.size to color(intensities[it]) },
    )
}

@Composable
private fun heatmapColors() = HeatmapColors(Palette.gray5, Palette.blue)

private class DiscreteState(val name: String, val icon: ImageVector, val rotated: Boolean, val p: Double, val color: Color)

private const val DISCRETE_FRACTION = 0.24f
private val HEATMAP_GAP = 6.dp
private val HEATMAP_HEIGHT = 24.dp

/**
 * P(state) and P(speed) on one horizontal axis as a heatmap row: the four discrete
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
    val colors = heatmapColors()
    val secondary = Palette.secondary
    val axisColor = secondary.copy(alpha = secondary.alpha * 0.4f)
    val measurer = rememberTextMeasurer()

    Card {
        Column(
            Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "State and speed belief" },
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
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
                                drawRect(colors.color(intensity), Offset(k * cw, 0f), Size(cw + 0.5f, size.height))
                            }
                        }
                        Canvas(Modifier.weight(1f - DISCRETE_FRACTION).fillMaxHeight().clip(RoundedCornerShape(5.dp))) {
                            val dv = max(belief.speedStep, 1e-6)
                            drawRect(colors.brush(p.drop(1).map { (it / dv * 2.0).coerceIn(0.0, 1.0).pow(0.55) }))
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
private val EMU_DIAGRAM_HEIGHT = 20.dp

/**
 * P(position along the train) from the 1 Hz particle filter: a heatmap row along
 * the 7-car consist from its north end to its south end, with a simplified diagram of the
 * Caltrain EMU cars underneath (North cab "N", five intermediate cars, South cab "S").
 * Until the first stop starts the filter, what it will start from: anywhere along the train alike.
 */
@Composable
fun TrainPositionChart(belief: Belief) {
    val hist = belief.trainPositionP.takeIf { it.isNotEmpty() } ?: DoubleArray(TRAIN_CARS) { 1.0 / TRAIN_CARS }
    val colors = heatmapColors()
    val secondary = Palette.secondary
    val labelColor = LocalContentColor.current.copy(alpha = 0.72f)
    val measurer = rememberTextMeasurer()

    Card {
        Column(
            Modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = "Position along train belief" },
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Canvas(Modifier.fillMaxWidth().height(HEATMAP_HEIGHT).clip(RoundedCornerShape(5.dp))) {
                // Relative to uniform: full blue at 7x (all of it within one car)
                drawRect(colors.brush(hist.map { (it * hist.size / TRAIN_CARS).coerceIn(0.0, 1.0).pow(0.6) }))
            }
            Canvas(Modifier.fillMaxWidth().height(EMU_DIAGRAM_HEIGHT)) {
                drawEMU(secondary, labelColor, measurer)
            }
        }
    }
}

private fun DrawScope.drawEMU(secondary: Color, labelColor: Color, measurer: TextMeasurer) {
    val w = size.width
    val h = size.height
    val slot = w / TRAIN_CARS
    val gap = 2.4.dp.toPx()
    val wheelR = 1.8.dp.toPx()
    val yRail = h - 0.5.dp.toPx()
    val wheelY = yRail - wheelR
    val yTop = 1.0.dp.toPx()
    val yBot = yRail - 2 * wheelR
    val bodyH = max(yBot - yTop, 4f)
    val wheelDx = 2.6.dp.toPx()
    val cornerR = 1.4.dp.toPx()
    val inset = 0.5.dp.toPx()

    val fillColor = secondary.copy(alpha = secondary.alpha * 0.20f)
    val strokeColor = secondary.copy(alpha = secondary.alpha * 0.90f)
    val couplerColor = secondary.copy(alpha = secondary.alpha * 0.55f)
    val railColor = secondary.copy(alpha = secondary.alpha * 0.45f)
    val stroke = Stroke(width = 1.1.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
    val textStyle = TextStyle(fontSize = 10.sp, fontWeight = FontWeight.Bold, color = labelColor)

    // Rail line
    drawLine(railColor, Offset(0f, yRail), Offset(w, yRail), 0.9.dp.toPx(), cap = StrokeCap.Round)

    // Gangways / couplers between adjacent cars
    val couplerPad = 0.3.dp.toPx()
    for (c in 1 until TRAIN_CARS) {
        val cx = c * slot
        drawRect(couplerColor, Offset(cx - gap / 2 - couplerPad, yTop + 0.24f * bodyH), Size(gap + 2 * couplerPad, 0.52f * bodyH))
    }

    for (c in 0 until TRAIN_CARS) {
        val x0 = c * slot + if (c == 0) inset else gap / 2
        val x1 = (c + 1) * slot - if (c == TRAIN_CARS - 1) inset else gap / 2
        val cw = max(x1 - x0, 2f)

        // Two bogie wheel pairs per car
        val bogies = when (c) {
            0 -> floatArrayOf(0.28f, 0.76f)
            TRAIN_CARS - 1 -> floatArrayOf(0.24f, 0.72f)
            else -> floatArrayOf(0.23f, 0.77f)
        }
        for (bf in bogies) {
            val bx = x0 + bf * cw
            drawCircle(strokeColor, wheelR, Offset(bx - wheelDx, wheelY))
            drawCircle(strokeColor, wheelR, Offset(bx + wheelDx, wheelY))
        }

        if (c == 0 || c == TRAIN_CARS - 1) {
            val noseLeft = c == 0
            val cab = cabPath(x0, x1, yTop, yBot, cornerR, noseLeft)
            drawPath(cab, fillColor)
            drawPath(cab, strokeColor, style = stroke)

            val tx = x0 + (if (noseLeft) 0.57f else 0.43f) * cw
            label(measurer, if (noseLeft) "N" else "S", textStyle, Offset(tx, (yTop + yBot) / 2f), Alignment.Center)
        } else {
            val cr = CornerRadius(cornerR)
            drawRoundRect(fillColor, Offset(x0, yTop), Size(cw, bodyH), cr)
            drawRoundRect(strokeColor, Offset(x0, yTop), Size(cw, bodyH), cr, style = stroke)
        }
    }
}

private fun cabPath(x0: Float, x1: Float, yTop: Float, yBot: Float, r: Float, noseLeft: Boolean): Path {
    val w = x1 - x0
    val h = yBot - yTop
    return Path().apply {
        if (noseLeft) {
            moveTo(x1 - r, yTop)
            lineTo(x0 + 0.30f * w, yTop)
            cubicTo(x0 + 0.15f * w, yTop, x0 + 0.03f * w, yTop + 0.38f * h, x0, yBot - 0.22f * h)
            cubicTo(x0, yBot - 0.06f * h, x0 + 0.02f * w, yBot, x0 + 0.07f * w, yBot)
            lineTo(x1 - r, yBot)
            cubicTo(x1 - 0.45f * r, yBot, x1, yBot - 0.45f * r, x1, yBot - r)
            lineTo(x1, yTop + r)
            cubicTo(x1, yTop + 0.45f * r, x1 - 0.45f * r, yTop, x1 - r, yTop)
        } else {
            moveTo(x0 + r, yTop)
            lineTo(x1 - 0.30f * w, yTop)
            cubicTo(x1 - 0.15f * w, yTop, x1 - 0.03f * w, yTop + 0.38f * h, x1, yBot - 0.22f * h)
            cubicTo(x1, yBot - 0.06f * h, x1 - 0.02f * w, yBot, x1 - 0.07f * w, yBot)
            lineTo(x0 + r, yBot)
            cubicTo(x0 + 0.45f * r, yBot, x0, yBot - 0.45f * r, x0, yBot - r)
            lineTo(x0, yTop + r)
            cubicTo(x0, yTop + 0.45f * r, x0 + 0.45f * r, yTop, x0 + r, yTop)
        }
        close()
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

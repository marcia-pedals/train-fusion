package io.github.marcia_pedals.trainfusion.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.wrapContentSize
import androidx.compose.foundation.layout.wrapContentWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.DoorFront
import androidx.compose.material.icons.filled.DoorSliding
import androidx.compose.material.icons.filled.East
import androidx.compose.material.icons.filled.Hearing
import androidx.compose.material.icons.filled.NorthEast
import androidx.compose.material.icons.filled.SouthEast
import androidx.compose.material.icons.filled.Tram
import androidx.compose.material.icons.filled.UnfoldMore
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.marcia_pedals.trainfusion.core.inference.AccelDial
import io.github.marcia_pedals.trainfusion.core.inference.Belief
import io.github.marcia_pedals.trainfusion.core.inference.LiveDial
import io.github.marcia_pedals.trainfusion.core.inference.Replay
import io.github.marcia_pedals.trainfusion.core.inference.StopPattern
import io.github.marcia_pedals.trainfusion.core.inference.Vec2
import io.github.marcia_pedals.trainfusion.core.inference.times
import io.github.marcia_pedals.trainfusion.core.recording.RideInfo
import io.github.marcia_pedals.trainfusion.core.recording.stationShortName
import io.github.marcia_pedals.trainfusion.recording.SharedModel
import android.text.format.DateFormat
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/** The tabs under the status card. */
enum class BeliefTab(val title: String) { TRIP("Trip"), SENSORS("Sensors"), BELIEF("Belief"), TRAIN("Train") }

/**
 * What the model believes, for someone glancing at their phone on a train: what the train is
 * doing, and under it tabs: the trip (where the train is, and where it has stopped), the
 * sensors (what they measure), the localiser's belief (where the train last stopped, and
 * which stop pattern it runs, as probabilities) and, while recording, the train (the car typed
 * in, with a way to change it) (ios/TrainRecorder/BeliefView.swift).
 *
 * Fills the height it is given: what doesn't fit scrolls, in the Trip tab only the stops,
 * the rest of the screen staying put.
 *
 * `dial`: the acceleration dial between beliefs; `initialTab`: for screenshots.
 * `rawSpectra`: the Sensors tab's spectra as measured rather than as the combs read them
 * (Settings keeps it; `onRawSpectra` changes it, and without it the view keeps its own).
 * `ride`, `onEditRide`: the car typed in, and how to change it: the Train tab, shown only with
 * onEditRide. `tripOverride`, `onSetTrip`: the trip typed in over the inferred one, and how to
 * change it (the trip sheet).
 */
@Composable
fun BeliefView(
    belief: Belief?,
    start: Long?,
    message: String?,
    waiting: String,
    units: Units,
    dial: LiveDial? = null,
    initialTab: BeliefTab = BeliefTab.TRIP,
    rawSpectra: Boolean = true,
    onRawSpectra: ((Boolean) -> Unit)? = null,
    modifier: Modifier = Modifier,
    ride: RideInfo? = null,
    onEditRide: (() -> Unit)? = null,
    tripOverride: Int? = null,
    onSetTrip: ((Int?) -> Unit)? = null,
    editingTrip: Boolean = false,  // (the trip sheet open, for screenshots)
) {
    val b = belief ?: Belief()
    val context = LocalContext.current
    var tab by rememberSaveable { mutableStateOf(initialTab) }
    var ownRaw by rememberSaveable { mutableStateOf(rawSpectra) }
    val raw = if (onRawSpectra != null) rawSpectra else ownRaw
    Column(modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (message != null) Text(message, style = MaterialTheme.typography.bodySmall, color = Palette.red)
        StatusCard(b, if (belief == null) waiting else null, units)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            val all = BeliefTab.entries.filter { it != BeliefTab.TRAIN || onEditRide != null }
            all.forEachIndexed { i, t ->
                SegmentedButton(selected = tab == t, onClick = { tab = t }, shape = SegmentedButtonDefaults.itemShape(i, all.size), icon = {}) {
                    Text(t.title, maxLines = 1, fontSize = 13.sp)
                }
            }
        }
        when (tab) {
            BeliefTab.TRIP -> {
                PlaceCard(b, units)
                HorizontalDivider(color = Palette.separator, thickness = 0.5.dp)
                // the belief's schedule, or the trip override's
                val overridden = remember(tripOverride, start) { tripOverride?.let { scheduled(context, it, start) ?: emptyList() } }
                StopsCard(
                    b.stopLog, b.place?.confidence ?: 0.0, b.second, b.trip, overridden ?: b.schedule, start, Modifier.weight(1f),
                    tripOverride = tripOverride, onSetTrip = onSetTrip, editingTrip = editingTrip,
                )
            }
            BeliefTab.SENSORS -> Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                SensorsCard(b, dial, raw, onRawSpectra ?: { ownRaw = it })
            }
            BeliefTab.BELIEF -> Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                StatesChart(b)
                SpeedChart(b, units)
                LocaliserCard(b)
                PatternsCard(b)
            }
            BeliefTab.TRAIN -> Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                TrainCard(ride, onEdit = onEditRide ?: {})
                Card {
                    Text("We can probably measure some interesting stuff about the train and show it here, but I haven't implemented that yet.",
                        color = Palette.secondary, modifier = Modifier.padding(8.dp))
                }
            }
        }
    }
}

/** The car typed in and where in it, on one line, and Edit (the sheet that asked for it). */
@Composable
private fun TrainCard(ride: RideInfo?, onEdit: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(start = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        val car = ride?.car
        if (car != null) {
            Text(listOfNotNull(car.toString(), ride.position.takeIf { it != RideInfo.Position.UNSPECIFIED }?.raw?.replaceFirstChar { it.uppercase() },
                ride.end.label).joinToString(" · "), style = Mono, modifier = Modifier.weight(1f))
        } else {
            Text("No car entered", color = Palette.secondary, modifier = Modifier.weight(1f))
        }
        TextButton(onClick = onEdit) { Text(if (car == null) "Enter" else "Edit") }
    }
}

/**
 * The GTFS trip named `trip` on the service day of a ride that started at `start` (ms): its
 * stations and when it is scheduled to leave each, in travel order; null if there is none.
 */
private fun scheduled(context: android.content.Context, trip: Int, start: Long?): List<Belief.Scheduled>? =
    start?.let { SharedModel.departures(context, trip, it / 1000.0) }

/** Miles and mph, or kilometres and km/h (Settings). */
data class Units(val metric: Boolean) {
    val speedName: String get() = if (metric) "km/h" else "mph"
    fun speed(metresPerSecond: Double) = metresPerSecond * if (metric) 3.6 else 2.23694
    val distanceName: String get() = if (metric) "km" else "mi"
    fun distance(metres: Double) = String.format(Locale.US, "%.1f %s", metres / if (metric) 1000.0 else 1609.344, distanceName)
}

/** A section of the Trip tab, which has no cards: its sections are on the page itself, set apart by space and hairlines. */
@Composable
private fun TripSection(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 8.dp), content = content)
}

@Composable
internal fun Card(content: @Composable () -> Unit) {
    Box(Modifier.fillMaxWidth().background(Palette.card, RoundedCornerShape(14.dp)).padding(horizontal = 12.dp, vertical = 10.dp)) { content() }
}

internal val Mono = TextStyle(fontFeatureSettings = "tnum")

/** The first index of the largest value (as Swift's max(by:)), or -1 if there are none. */
private fun DoubleArray.argmax(): Int {
    if (isEmpty()) return -1
    var best = 0
    for (i in indices) if (this[best] < this[i]) best = i
    return best
}

/** One line: what the train is doing right now. */
@Composable
private fun StatusCard(belief: Belief, waiting: String?, units: Units) {
    val mode = belief.modeP.argmax()
    val moving = belief.stops > 0 && mode == 0
    data class Look(val text: String, val icon: androidx.compose.ui.graphics.vector.ImageVector, val color: Color)
    val look = when {
        waiting != null -> Look(waiting, Icons.Filled.Hearing, Palette.secondary)
        // before the first door chime (opening or closing) the model can't tell a platform from a train
        belief.stops == 0 -> Look("Listening for door chimes…", Icons.Filled.Hearing, Palette.secondary)
        mode == 0 -> {
            // 90 % of the belief lies within 1.645 sd
            val v = units.speed(belief.speedMean)
            val ci = units.speed(1.645 * belief.speedSd)
            Look("${v.roundToInt()} ± ${ceil(ci).toInt()} ${units.speedName}", Icons.Filled.Tram, Palette.blue)
        }
        mode == 2 -> Look("Doors opening", Icons.Filled.DoorSliding, Palette.green)
        mode == 3 -> Look("Doors open", Icons.Filled.DoorSliding, Palette.green)
        mode == 4 -> Look("Doors closing", Icons.Filled.DoorFront, Palette.orange)
        else -> Look("Train stopped", Icons.Filled.Tram, Palette.teal)
    }
    // what the train is doing with its speed, the most likely of braking, coasting and
    // accelerating, as an arrow
    val p = belief.regimeP
    val regime = if (p.size != 3) null else listOf(
        Look("Braking", Icons.Filled.SouthEast, Palette.red) to p[0],
        Look("Coasting", Icons.Filled.East, Palette.blue) to p[1],
        Look("Accelerating", Icons.Filled.NorthEast, Palette.green) to p[2],
    ).let { options -> options[DoubleArray(options.size) { options[it].second }.argmax()].first }
    Card {
        // the same height whatever it says, so nothing below jumps
        Row(Modifier.fillMaxWidth().height(32.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Icon(look.icon, contentDescription = null, tint = look.color, modifier = Modifier.size(28.dp))
            FitText(look.text, 22.sp, Modifier.weight(1f), weight = FontWeight.SemiBold, style = Mono)
            if (moving && regime != null) {
                Icon(regime.icon, contentDescription = regime.text, tint = regime.color, modifier = Modifier.size(28.dp))
            }
        }
    }
}

/**
 * How the position card draws the line: on the way between two stations (which includes
 * pulling in: the train at the leg's far end until the stop is counted); or standing at a
 * station, shown between the one before and the one after.
 */
private enum class PlacePhase { BETWEEN, STATION }

/** What the position card shows: the stops at the ends of the line, as labelled, and where the train is between them. */
private data class Line(
    val previous: End? = null,  // the stop before `last`, shown when standing at `last`
    val last: End,
    val next: End?,  // null at the end of the line
    val progress: Double,  // 0 at `last` ... 1 at `next`
    val phase: PlacePhase = PlacePhase.BETWEEN,
) {
    data class End(
        val id: String,  // what it is, for animating a change of phase
        val name: String,
        val distance: String? = null,  // from `last`, to `next`
    )
}

/**
 * Stop n and stop n + 1, n the stops counted so far (the first door chime is stop 1; before
 * it the train is taken to stand at stop 1). With no idea how long the leg is, the train goes
 * half way in its first 2 km, half the rest in the next 2 km, and so on.
 */
private fun counted(b: Belief, u: Units): Line {
    val n = max(b.stops, 1)
    val metres = if (b.stops > 0) b.distanceSinceStop else 0.0
    return Line(
        last = Line.End("stop $n", "Stop $n", u.distance(metres)),
        next = Line.End("stop ${n + 1}", "Stop ${n + 1}", "? ${u.distanceName}"),
        progress = 1 - 2.0.pow(-metres / 2000),
    )
}

/** The station of the real stop before the last one, if it can stand on the line next to the others. */
private fun previous(b: Belief, p: Belief.Place): String? {
    val real = b.stopLog.mapNotNull { it.station }
    if (real.size < 2 || real.last() != p.last) return null
    val name = real[real.size - 2]
    return if (name != p.last && name != p.next) name else null
}

private fun phase(b: Belief, p: Belief.Place): PlacePhase {
    if (previous(b, p) == null || b.modeP.isEmpty()) return PlacePhase.BETWEEN
    // Only once the latest stop has been counted (the train has stood for 5 s or so) and
    // taken to be at this station: until then `p` is still the leg being finished.
    if (b.stopLog.lastOrNull()?.station != p.last || b.distanceSinceStop >= 50) return PlacePhase.BETWEEN
    // standing, and after that until the train is clearly moving
    return if (b.modeP[0] < 0.8) PlacePhase.STATION else PlacePhase.BETWEEN
}

private fun line(b: Belief, u: Units): Line {
    val p = b.place
    if (p == null || p.confidence <= 0.6) return counted(b, u)
    val mark = if (p.confidence > 0.9) "" else "?"
    fun end(station: String, metres: Double? = null) = Line.End(station, stationShortName(station) + mark, metres?.let(u::distance))
    return Line(
        previous = previous(b, p)?.let { end(it) },
        last = end(p.last, p.metresFromLast),
        next = p.next?.let { end(it, p.metresToNext ?: 0.0) },
        progress = if (p.next == null) 0.0 else p.progress,
        phase = phase(b, p),
    )
}

/**
 * Where the train is: the stop it last stood at, the next one, and how far along it has got.
 * How it names them depends on how sure the model is of the station:
 *  - not fairly sure (or no door chime heard yet): stops are only counted, "Stop n" →
 *    "Stop n+1", with the distance since stop n and none to the next;
 *  - fairly sure: station names, each marked "?", with their distances;
 *  - confident: station names as they are.
 */
@Composable
private fun PlaceCard(belief: Belief, units: Units) {
    TripSection { StationBar(line(belief, units), (belief.modeP.firstOrNull() ?: 0.0) > 0.5) }
}

private val NAME_HEIGHT = 20.dp
private val DISTANCE_HEIGHT = 18.dp

/**
 * The line with its stops and the train. Stops are placed along it by a number: 0 the left
 * end, 1 the right end, outside that off the card. The two phases differ only in those
 * numbers, so a change of phase slides the stops to their new places (and nothing else is
 * animated: the train's own progress, or a jump to another station, is not).
 */
@Composable
private fun StationBar(line: Line, moving: Boolean) {
    data class Node(val id: String, val name: String, val x: Float, val distance: String? = null)
    val phase = line.phase
    val nodes = buildList {
        when (phase) {
            PlacePhase.BETWEEN -> {
                line.previous?.let { add(Node(it.id, it.name, -1f)) }
                add(Node(line.last.id, line.last.name, 0f, line.last.distance))
                line.next?.let { add(Node(it.id, it.name, 1f, it.distance)) }
            }
            PlacePhase.STATION -> {
                line.previous?.let { add(Node(it.id, it.name, 0f)) }
                add(Node(line.last.id, line.last.name, 0.5f))
                line.next?.let { add(Node(it.id, it.name, 1f)) }
            }
        }
    }
    val trainTarget = when (phase) {
        PlacePhase.BETWEEN -> line.progress.toFloat()
        PlacePhase.STATION -> 0.5f
    }
    // animate only what a change of phase moves
    val lastPhase = remember { mutableStateOf(phase) }
    val phaseChanged = lastPhase.value != phase
    SideEffect { lastPhase.value = phase }

    @Composable
    fun animated(target: Float): Float {
        val a = remember { Animatable(target) }
        LaunchedEffect(target) {
            if (phaseChanged) a.animateTo(target, tween(700, easing = FastOutSlowInEasing)) else a.snapTo(target)
        }
        return a.value
    }

    val trainX = animated(trainTarget)
    val xs = HashMap<String, Float>()
    for (node in nodes) key(node.id) { xs[node.id] = animated(node.x) }
    fun visible(x: Float) = x >= -0.01f && x <= 1.01f
    val blue = Palette.blue
    val gray2 = Palette.gray2
    val gray4 = Palette.gray4
    val bg = Palette.background
    val teal = Palette.teal
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        // the names above the line, the distances to them under it
        Labels(nodes.map { LabelNode(it.id, xs[it.id] ?: it.x, it.x) }, phase, NAME_HEIGHT) { i, side, align ->
            FitText(nodes[i].name, if (side) 13.sp else 15.sp, Modifier.fillMaxWidth(), weight = if (side) null else FontWeight.SemiBold,
                color = if (side) Palette.secondary else LocalContentColor.current, textAlign = align, minScale = 0.6f)
        }
        BoxWithConstraints(Modifier.fillMaxWidth().height(28.dp)) {
            val w = maxWidth - 28.dp
            Canvas(Modifier.fillMaxWidth().height(28.dp)) {
                val y = size.height / 2
                val inset = 14.dp.toPx()
                drawRoundRect(gray4, Offset(inset, y - 3.dp.toPx()), Size(size.width - 2 * inset, 6.dp.toPx()), CornerRadius(3.dp.toPx()))
                drawRoundRect(blue, Offset(inset, y - 3.dp.toPx()), Size(max(w.toPx() * trainX, 0f), 6.dp.toPx()), CornerRadius(3.dp.toPx()))
                for (node in nodes) {
                    val x = xs[node.id] ?: node.x
                    if (!visible(x)) continue
                    val cx = 14.dp.toPx() + w.toPx() * x
                    if (x <= trainX + 0.001f) {
                        drawCircle(blue, 6.dp.toPx(), Offset(cx, y))
                    } else {
                        drawCircle(bg, 6.dp.toPx(), Offset(cx, y))
                        drawCircle(gray2, 4.5.dp.toPx(), Offset(cx, y), style = Stroke(3.dp.toPx()))
                    }
                }
            }
            Box(Modifier.offset(x = w * trainX).size(28.dp).background(if (moving) blue else teal, CircleShape), contentAlignment = Alignment.Center) {
                Icon(Icons.Filled.Tram, contentDescription = null, tint = Color.White, modifier = Modifier.size(17.dp))
            }
        }
        Box {
            Labels(nodes.map { LabelNode(it.id, xs[it.id] ?: it.x, it.x) }, phase, DISTANCE_HEIGHT) { i, _, align ->
                val d = nodes[i].distance
                val shown by animateFloatAsState(if (d != null) 1f else 0f, tween(300), label = "distance")
                if (d != null) Text(d, fontSize = 13.sp, style = Mono, color = Palette.secondary, maxLines = 1, textAlign = align,
                    modifier = Modifier.fillMaxWidth().alpha(shown))
            }
            if (line.next == null && phase == PlacePhase.BETWEEN) {
                Text("end of the line", fontSize = 15.sp, color = Palette.secondary, textAlign = TextAlign.End, maxLines = 1,
                    modifier = Modifier.fillMaxWidth())
            }
        }
    }
}

private class LabelNode(val id: String, val x: Float, val target: Float)

/**
 * A row of labels, one for each stop on the line, each over (or under) its place: left-aligned
 * at 0, centred at 0.5, right-aligned at 1; a stop off the card laid out at the edge and then
 * pushed out. Each gets its own share of the width, so labels never overlap.
 */
@Composable
private fun Labels(nodes: List<LabelNode>, phase: PlacePhase, height: androidx.compose.ui.unit.Dp,
                   label: @Composable (Int, Boolean, TextAlign) -> Unit) {
    BoxWithConstraints(Modifier.fillMaxWidth().height(height)) {
        val total = maxWidth
        nodes.forEachIndexed { i, node ->
            key(node.id) {
                val edge = node.x.coerceIn(0f, 1f)
                val targetEdge = node.target.coerceIn(0f, 1f)
                val side = phase == PlacePhase.STATION && node.target != 0.5f
                // when standing at a station a little more for it than for its neighbours
                val share = if (phase == PlacePhase.STATION) (if (node.target == 0.5f) 0.4f else 0.3f) else 0.5f
                val labelWidth = total * share - 4.dp
                val left = (total - labelWidth) * edge + total * ((node.x - edge) * 0.5f)
                val align = when (targetEdge) { 0f -> TextAlign.Start; 1f -> TextAlign.End; else -> TextAlign.Center }
                val visible = node.x >= -0.01f && node.x <= 1.01f
                Box(Modifier.offset(x = left).width(labelWidth).alpha(if (visible) 1f else 0f)) { label(i, side, align) }
            }
        }
    }
}

/** Clock times with seconds, in 12 or 24 hours as the phone is set. */
@Composable
private fun rememberClock(): SimpleDateFormat {
    val context = LocalContext.current
    val h24 = DateFormat.is24HourFormat(context)
    return remember(h24) {
        val locale = Locale.getDefault()
        SimpleDateFormat(DateFormat.getBestDateTimePattern(locale, if (h24) "Hmmss" else "hmmssa"), locale)
    }
}

/** The widest a clock time can be, as `clock` writes them: 10:00:00 PM, or 22:00:00. */
private fun depTemplate(clock: SimpleDateFormat): String {
    val late = java.util.Calendar.getInstance().apply {
        set(java.util.Calendar.HOUR_OF_DAY, 22); set(java.util.Calendar.MINUTE, 58); set(java.util.Calendar.SECOND, 58)
    }
    return clock.format(late.time).map { if (it.isDigit()) '0' else it }.joinToString("")
}

/**
 * The widest a delay and a dwell can be: their columns are as wide as these (whatever the
 * text size), so they don't change width as the ride goes on. (A delay of 10 minutes or more
 * runs a little into the gap before it.)
 */
private const val DELAY_TEMPLATE = "+0:00"
private const val DWELL_TEMPLATE = "0:00"

private sealed interface StopRow {
    val id: String
    data class Observed(val n: Int, val stop: Belief.Stop?) : StopRow { override val id get() = "o$n" }  // nil: stop 1, before any door chime
    data class Upcoming(val k: Int, val station: String, val time: Double) : StopRow { override val id get() = "u$k" }  // its place in the trip, its station, scheduled Unix s
}

/**
 * A cell of a fixed width (that of `template`, in the cell's font, and a "?"), its content
 * against the right edge and the "?" after it when `guess`, so values line up whether marked
 * or not.
 */
@Composable
private fun Cell(template: String, size: TextUnit, modifier: Modifier = Modifier, guess: Boolean = false, content: @Composable () -> Unit = {}) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        Box(contentAlignment = Alignment.CenterEnd) {
            Text(template, fontSize = size, style = Mono, color = Color.Transparent, maxLines = 1, softWrap = false)
            // (as wide and as tall as its content needs: a header's label is in a bigger font than its column)
            Box(Modifier.matchParentSize().wrapContentSize(Alignment.CenterEnd, unbounded = true), contentAlignment = Alignment.CenterEnd) { content() }
        }
        Text("?", fontSize = size, style = Mono, color = if (guess) Palette.secondary else Color.Transparent, maxLines = 1)
    }
}

private fun delay(seconds: Double): String {
    val s = seconds.roundToInt()
    val a = abs(s)
    val sign = if (s < 0) "-" else "+"
    return if (a < 60) "$sign$a" else String.format(Locale.US, "%s%d:%02d", sign, a / 60, a % 60)
}

/**
 * A stop's departure and dwell, in seconds into the recording, each marked when it is a guess
 * from when the train stood and moved rather than from the door chimes:
 *  - doors heard closing: it left then; it dwelt from the doors opening (else, a guess, from
 *    when it stopped);
 *  - still there, the doors not heard closing: as if it left now, so the times count up;
 *  - gone, the doors not heard closing: it left (a guess) when it was first moving, and dwelt
 *    (a guess) from the doors opening, else from when it stopped.
 */
private class Timing(val dep: Int, val depGuess: Boolean, val dwell: Int, val dwellGuess: Boolean)

private fun timing(stop: Belief.Stop, second: Int): Timing {
    val closed = stop.closed
    if (closed != null) return Timing(closed, false, closed - (stop.opened ?: stop.stood), stop.opened == null)
    val left = stop.left
    if (left == null) {  // still there
        val now = max(second, stop.stood)
        return Timing(now, false, now - (stop.opened ?: stop.stood), stop.opened == null)
    }
    return Timing(left, true, left - (stop.opened ?: stop.stood), true)
}

/** The three cells of a row: departure, delay and dwell. */
@Composable
private fun RowScope.Cells(
    template: String, dep: String?, depGuess: Boolean = false, depGrey: Boolean = false,
    delay: String? = null, dwell: String? = null, dwellGuess: Boolean = false,
) {
    Cell(template, 15.sp, Modifier.padding(start = 6.dp), depGuess) {
        Text(dep ?: "–", fontSize = 15.sp, style = Mono, maxLines = 1, softWrap = false,
            color = if (depGrey || dep == null) Palette.secondary else LocalContentColor.current)
    }
    Cell(DELAY_TEMPLATE, 13.sp, guess = depGuess) {
        if (delay != null) Text(delay, fontSize = 13.sp, style = Mono, color = Palette.secondary, maxLines = 1, softWrap = false)
    }
    Cell(DWELL_TEMPLATE, 13.sp, Modifier.padding(start = 6.dp), dwellGuess) {
        if (dwell != null) Text(dwell, fontSize = 13.sp, style = Mono, color = Palette.secondary, maxLines = 1, softWrap = false)
    }
}

/**
 * The stops, in order: those so far, then, once the trip is known, the stops still to come on
 * its schedule. Like the position card, the stops so far are counted ("Stop 1", "Stop 2", ...)
 * until the station is fairly sure, then named, each marked "?" until it is confident. Before
 * the first door chime the train is taken to stand at stop 1. A stop the model takes to be
 * somewhere other than a station (a hold at a signal) says so; stations where no doors were
 * heard are in grey.
 *
 * Columns: when the train left (departure, a clock time as the phone shows them), how far that
 * was off the schedule (delay; only with a trip) and how long it stood with its doors open
 * (dwell), as [timing] makes them. A stop still to come shows only when it is scheduled to
 * leave, in grey. The trip ([short], or the override) heads the stops' column, with onSetTrip
 * a button to the trip sheet.
 *
 * A trip override replaces the inferred trip: its schedule is the GTFS trip of that name on the
 * ride's service day, or, if there is none, no schedule (no delays, no stops to come).
 *
 * `stopLog`, `confidence` (Place.confidence), `second` and `trip` are the belief's; `schedule`
 * is the one the delays are against (the trip override's, if there is one). Shown live (from
 * the belief), and for a ride in History (from what its `Ride` kept of the final belief).
 * `observedOnly`: only the stops the model found: no stops still to come, and no "Stop 1"
 * before the first (for a finished ride).
 */
@Composable
internal fun StopsCard(
    stopLog: List<Belief.Stop>,
    confidence: Double,
    second: Int,
    trip: Belief.Trip,
    schedule: List<Belief.Scheduled>,
    start: Long?,
    modifier: Modifier,
    observedOnly: Boolean = false,
    tripOverride: Int? = null,
    onSetTrip: ((Int?) -> Unit)? = null,
    editingTrip: Boolean = false,  // (the trip sheet open at first, for screenshots)
) {
    var editingTrip by remember { mutableStateOf(editingTrip && onSetTrip != null) }
    val context = LocalContext.current
    val clock = rememberClock()
    val template = remember(clock) { depTemplate(clock) }
    fun clockTime(s: Int): String =
        if (start == null) String.format(Locale.US, "%d:%02d", s / 60, s % 60) else clock.format(Date(start + s * 1000L))
    val named = confidence > 0.6
    val mark = if (confidence > 0.9) "" else "?"
    val whenAt = HashMap<String, Double>()
    for (s in schedule) whenAt.putIfAbsent(s.station, s.time)
    val rows = ArrayList<StopRow>()
    if (stopLog.isEmpty()) { if (!observedOnly) rows.add(StopRow.Observed(1, null)) }
    else stopLog.forEachIndexed { i, s -> rows.add(StopRow.Observed(i + 1, s)) }
    // the trip's stops after the last one seen
    if (!observedOnly) {
        val seen = stopLog.lastOrNull { s -> s.station?.let { whenAt.containsKey(it) } ?: false }?.station
        val k = seen?.let { st -> schedule.indexOfFirst { it.station == st } } ?: -1
        if (k >= 0) for (j in k + 1 until schedule.size) rows.add(StopRow.Upcoming(j, schedule[j].station, schedule[j].time))
    }

    TripSection(modifier) {
        Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            // the trip over the stops, the columns' names over theirs
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                Row(Modifier.weight(1f)) {
                    val name = tripOverride?.let { "Trip $it" } ?: trip.short
                    // (a button to the trip sheet only where the trip can be changed)
                    if (onSetTrip != null) {
                        Row(Modifier.clickable { editingTrip = true }, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(name, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                            Icon(Icons.Filled.UnfoldMore, contentDescription = null, tint = Palette.secondary, modifier = Modifier.size(16.dp))
                        }
                    } else {
                        Text(name, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                    }
                }
                // (each label in the header's size, over a column as wide as the rows')
                Cell(template, 15.sp, Modifier.padding(start = 6.dp)) { HeaderLabel("departure") }
                Cell(DELAY_TEMPLATE, 13.sp) { HeaderLabel("delay") }
                Cell(DWELL_TEMPLATE, 13.sp, Modifier.padding(start = 6.dp)) { HeaderLabel("dwell") }
            }
            HorizontalDivider(color = Palette.separator, thickness = 0.5.dp)
            // only the rows scroll, under the header
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                for (row in rows) key(row.id) {
                    Row(Modifier.fillMaxWidth().height(20.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                        when (row) {
                            is StopRow.Observed -> {
                                val stop = row.stop
                                val heard = stop?.opened != null || stop?.closed != null
                                val station = stop?.station
                                when {
                                    !named || stop == null -> Text("Stop ${row.n}", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1,
                                        modifier = Modifier.weight(1f))
                                    station != null -> FitText(stationShortName(station) + mark, 15.sp, Modifier.weight(1f), minScale = 0.7f,
                                        weight = FontWeight.SemiBold, color = if (heard) LocalContentColor.current else Palette.secondary)
                                    else -> FitText("Not a station$mark", 15.sp, Modifier.weight(1f), minScale = 0.7f, color = Palette.secondary)
                                }
                                if (stop != null) {
                                    val t = timing(stop, second)
                                    val scheduled = station?.let { whenAt[it] }
                                    val at = start?.let { it / 1000.0 + t.dep }
                                    Cells(
                                        template, clockTime(t.dep), t.depGuess,
                                        delay = if (at != null && scheduled != null) delay(at - scheduled) else null,
                                        dwell = String.format(Locale.US, "%d:%02d", t.dwell / 60, t.dwell % 60), dwellGuess = t.dwellGuess,
                                    )
                                } else {
                                    Cells(template, null)
                                }
                            }
                            is StopRow.Upcoming -> {
                                FitText(stationShortName(row.station), 15.sp, Modifier.weight(1f), minScale = 0.7f, weight = FontWeight.SemiBold,
                                    color = Palette.secondary)
                                Cells(template, clock.format(Date((row.time * 1000).toLong())), depGrey = true)
                            }
                        }
                    }
                }
            }
        }
    }
    if (editingTrip && onSetTrip != null) {
        TripSheet(trip, tripOverride, known = { scheduled(context, it, start) != null }, onSave = onSetTrip, onDismiss = { editingTrip = false })
    }
}

@Composable
private fun HeaderLabel(text: String) {
    Text(text, fontSize = 15.sp, color = Palette.secondary, maxLines = 1, softWrap = false)
}

/** For the stops card's header: the trip's name, "---" until it can be known, "–" when it can't be. */
val Belief.Trip.short: String
    get() = when (this) {
        is Belief.Trip.Named -> "Trip $name"
        Belief.Trip.NotYetKnown -> "Trip ---"
        Belief.Trip.Missing, Belief.Trip.UnknownPattern, Belief.Trip.NoneFits -> "Trip –"
    }

/** What the engine makes of the trip, in full. */
val Belief.Trip.long: String
    get() = when (this) {
        is Belief.Trip.Named -> name
        Belief.Trip.NotYetKnown -> "not yet known"
        Belief.Trip.UnknownPattern -> "not available - unknown stop pattern"
        Belief.Trip.NoneFits -> "no scheduled trip fits"
        Belief.Trip.Missing -> "not available - schedule data missing"
    }

/**
 * The trip, behind the stops card's button: what the engine makes of it, and an override. Save
 * refuses a malformed trip number, and warns of, but takes, one that isn't a GTFS trip on the
 * ride's service day (`known`); empty, it clears the override.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun TripSheet(trip: Belief.Trip, override: Int?, known: (Int) -> Boolean, onSave: (Int?) -> Unit, onDismiss: () -> Unit) {
    val state = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = state, containerColor = Palette.groupedBackground) {
        TripSheetContent(trip, override, known, onSave, onDismiss)
    }
}

/** The trip sheet's content (apart from the sheet, for screenshots). */
@Composable
internal fun TripSheetContent(trip: Belief.Trip, override: Int?, known: (Int) -> Boolean, onSave: (Int?) -> Unit, onDismiss: () -> Unit) {
    var text by remember { mutableStateOf(override?.toString() ?: "") }
    var problem by remember { mutableStateOf<String?>(null) }
    val typed = text.trim()
    /** A well-formed trip number that no GTFS trip that day has. */
    val unknown = RideInfo.tripProblem(typed) == null && typed.toIntOrNull()?.let { !known(it) } ?: false
    fun save() {
        if (typed.isEmpty()) {
            onSave(null)
        } else {
            problem = RideInfo.tripProblem(typed)
            val t = typed.toIntOrNull()
            if (problem != null || t == null) return
            onSave(t)
        }
        onDismiss()
    }
    Column(Modifier.padding(bottom = 16.dp).navigationBarsPadding().imePadding()) {
        Row(Modifier.padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = onDismiss, modifier = Modifier.width(80.dp)) { Text("Cancel") }
            Text("Trip", fontWeight = FontWeight.SemiBold, fontSize = 17.sp, textAlign = TextAlign.Center, modifier = Modifier.weight(1f))
            TextButton(onClick = { save() }, modifier = Modifier.width(80.dp)) { Text("Save", fontWeight = FontWeight.SemiBold) }
        }
        FormSection(null) { FormValueRow("Inferred", trip.long) }
        Column(Modifier.padding(bottom = 8.dp)) {
            FormSection(null) {
                FormTextFieldRow("Override", text, { text = it; problem = null }, placeholder = "123")
            }
            Column(Modifier.padding(horizontal = 32.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                val p = problem
                if (p != null) Text(p, fontSize = 13.sp, color = Palette.red)
                else if (unknown) Text("Trip does not match known GTFS trips.", fontSize = 13.sp, color = Palette.orange)
                Text("The app tries to figure out your trip, but please override it if it's wrong.", fontSize = 13.sp, color = Palette.secondary)
            }
        }
    }
}

/**
 * What the acceleration's tracker believes ([AccelDial]), drawn as if the screen were a window
 * onto the floor: every direction on it is that direction in the train, however the phone is
 * turned.
 *  - the rim: how likely each direction is the train's front. An even glow: nothing known;
 *    two opposite arcs: the axis, but not which end is the front; one arc: known;
 *  - the line: the train's axis, dashed until its front is known;
 *  - the patch at the centre: where zero acceleration may be (two standard deviations);
 *  - the two vectors from the centre, a dot at each one's head: the acceleration now, along
 *    the train's axis and across it (one vector, while there is no axis).
 * The belief changes once a second; between beliefs the dial follows the phone's turning and
 * the accelerometer ([LiveDial]), drawn 30 times a second.
 */
@Composable
private fun AccelDialView(dial: AccelDial, live: LiveDial?) {
    // a new frame at most 30 times a second: only the drawing reads it
    var frame by remember { mutableLongStateOf(0L) }
    LaunchedEffect(live) {
        var last = 0L
        while (true) withFrameNanos { t -> if (t - last >= 1_000_000_000L / 30) { last = t; frame++ } }
    }
    val background = Palette.background
    val secondary = Palette.secondary
    val blue = Palette.blue
    val orange = Palette.orange
    val teal = Palette.teal
    val primary = LocalContentColor.current
    Box(contentAlignment = Alignment.Center) {
        Canvas(Modifier.size(DIAL_SIZE).clearAndSetSemantics {}) {
            if (frame < 0) return@Canvas  // (reading it redraws this 30 times a second)
            // between beliefs: the phone's attitude and the reading as they are now
            val now = live?.shown(Replay.clock())
            val d = now?.dial ?: dial
            val on = d.screen(now?.attitude ?: d.attitude)
            val reading = on.m * (now?.reading ?: d.reading)
            drawDial(d.belief, on, reading, DialColors(background, secondary, blue, orange, teal, primary))
        }
    }
}

private val DIAL_SIZE = 200.dp
private const val DIAL_FULL = 1.5  // m/s^2 at the rim

private class DialColors(val background: Color, val secondary: Color, val blue: Color, val orange: Color, val teal: Color, val primary: Color)

private fun DrawScope.drawDial(belief: DoubleArray, on: AccelDial.Screen, reading: Vec2, colors: DialColors) {
    val c = Offset(size.width / 2, size.height / 2)
    val r = min(size.width, size.height) / 2
    val inner = r * 0.86f
    val k = inner / DIAL_FULL
    fun at(v: Vec2, scale: Double) = Offset(c.x + (v.x * scale).toFloat(), c.y - (v.y * scale).toFloat())
    fun point(v: Vec2): Offset {
        val length = v.length
        return at(if (length > DIAL_FULL) v * (DIAL_FULL / length) else v, k.toDouble())
    }
    val disc = Path().apply { addOval(Rect(c, inner)) }
    drawPath(disc, colors.background)
    for (ring in listOf(0.5, 1.0)) {
        drawCircle(colors.secondary.copy(alpha = colors.secondary.alpha * 0.25f), (ring * k).toFloat(), c, style = Stroke(0.5.dp.toPx()))
    }
    // the rim: one arc per direction (angles anticlockwise from x, the screen's y down)
    val n = belief.size
    val rimRadius = (r + inner) / 2 + 1.dp.toPx()
    for ((i, p) in belief.withIndex()) {
        val mid = -(on.first + on.sense * 2 * PI * i / n)
        val half = PI / n * 1.03
        drawArc(colors.blue.copy(alpha = min(1.0, 0.1 + p * n / 8).toFloat()),
            startAngle = Math.toDegrees(mid - half).toFloat(), sweepAngle = Math.toDegrees(2 * half).toFloat(), useCenter = false,
            topLeft = Offset(c.x - rimRadius, c.y - rimRadius), size = Size(2 * rimRadius, 2 * rimRadius), style = Stroke(r - inner - 2.dp.toPx()))
    }
    // the train's axis
    val axis = on.forward ?: on.axis
    if (axis != null) {
        drawLine(colors.blue.copy(alpha = 0.45f), at(-axis, inner.toDouble()), at(axis, inner.toDouble()), 1.dp.toPx(),
            pathEffect = if (on.forward == null) PathEffect.dashPathEffect(floatArrayOf(3.dp.toPx(), 3.dp.toPx())) else null)
    }
    // where zero may be: two standard deviations, inside the disc
    val (a, b, d) = Triple(on.zero.x, on.zero.y, on.zero.z)
    val l11 = sqrt(max(a, 0.0))
    val l21 = if (l11 > 0) b / l11 else 0.0
    val l22 = sqrt(max(d - l21 * l21, 0.0))
    val patch = Path()
    for (i in 0 until 48) {
        val ang = 2 * PI * i / 48
        val to = at(2.0 * Vec2(l11 * cos(ang), l21 * cos(ang) + l22 * sin(ang)), k.toDouble())
        if (i == 0) patch.moveTo(to.x, to.y) else patch.lineTo(to.x, to.y)
    }
    patch.close()
    clipPath(disc) {
        drawPath(patch, colors.orange.copy(alpha = 0.25f))
        drawPath(patch, colors.orange.copy(alpha = 0.7f), style = Stroke(1.dp.toPx()))
    }
    // the reading: along the axis and across it
    fun vector(v: Vec2, color: Color) {
        val head = point(v)
        drawLine(color, c, head, 2.5.dp.toPx(), cap = StrokeCap.Round)
        drawCircle(color, 3.5.dp.toPx(), head)
    }
    if (axis != null) {
        val across = Vec2(-axis.y, axis.x)
        vector((reading dot across) * across, colors.teal)
        vector((reading dot axis) * axis, colors.primary)
    } else {
        vector(reading, colors.primary)
    }
}

/**
 * What the sensors measure: the acceleration dial (once its tracker runs), and beside it the
 * accelerometer's vibration level and the audio's rumble, each in a card; then the two line
 * spectra the combs read: the motor tone's (audio) and the wheel lines' (accelerometer), raw
 * or as the combs read them (`raw`, a switch).
 */
@Composable
private fun SensorsCard(belief: Belief, live: LiveDial?, raw: Boolean, onRaw: (Boolean) -> Unit) {
    val shape = RoundedCornerShape(14.dp)
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        // three cards in a row: the dial, the accelerometer's level, the audio's rumble
        Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(Modifier.background(Palette.card, shape).padding(8.dp), contentAlignment = Alignment.Center) {
                val dial = belief.accelDial
                if (dial != null) {
                    AccelDialView(dial, live)
                } else {
                    Box(Modifier.size(DIAL_SIZE), contentAlignment = Alignment.Center) {
                        Text("Waiting for the accelerometer…", fontSize = 15.sp, color = Palette.secondary, textAlign = TextAlign.Center)
                    }
                }
            }
            for (levels in listOf(belief.levels.filter { it.name != "Rumble" }, belief.levels.filter { it.name == "Rumble" })) {
                LevelBars(levels, Modifier.weight(1f).fillMaxHeight().background(Palette.card, shape).padding(vertical = 10.dp, horizontal = 6.dp))
            }
        }
        // the spectra as the combs read them, or before the steady lines were taken out
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            listOf(true to "Raw", false to "Cleaned").forEachIndexed { i, (value, label) ->
                SegmentedButton(selected = raw == value, onClick = { onRaw(value) }, shape = SegmentedButtonDefaults.itemShape(i, 2), icon = {}) {
                    Text(label, maxLines = 1, fontSize = 13.sp)
                }
            }
        }
        CombChart("Sound", belief.tone, maxHz = 2400.0, tickHz = 500.0, unused = "not weighed", pool = 4, raw = raw)
        CombChart("Vibrations", belief.wheel, maxHz = 50.0, tickHz = 10.0, unused = "not weighed: phone handled", pool = 4, raw = raw)
    }
}

/** The Belief tab's cards say nothing until a leg has been run: at the first stop all they have is the prior (any station, the timetable's patterns). */
private fun waitingForLeg(belief: Belief) = belief.stops < 2

private class ProbabilityRow(val id: String, val name: String, val p: Double, val bold: Boolean)

/**
 * The localiser's top hypotheses: the station of the last real stop and the direction of
 * travel ("Millbrae SB"), each with its probability, most probable first; those the most
 * likely beats by [StopPattern.RULED_OUT] to 1 or more not in bold.
 */
@Composable
private fun LocaliserCard(belief: Belief) {
    val best = belief.stations.maxOfOrNull { it.p } ?: 0.0
    ProbabilityTable("Last stop", waitingForLeg(belief) || belief.stations.isEmpty(), belief.stations.map { s ->
        ProbabilityRow(s.id, stationShortName(s.name) + if (s.southbound) " SB" else " NB", s.p, s.p * StopPattern.RULED_OUT > best)
    })
}

/**
 * A card listing things and their probabilities: the name on the left (bold unless ruled
 * out), the probability against the right edge, so neither moves with what is in it; under
 * the header, while `waiting`, the waiting line instead.
 */
@Composable
private fun ProbabilityTable(title: String, waiting: Boolean, rows: List<ProbabilityRow>) {
    Card {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(5.dp)) {
            Row(Modifier.fillMaxWidth()) {
                Text(title, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = Palette.secondary, modifier = Modifier.weight(1f))
                Text("Probability", fontSize = 12.sp, fontWeight = FontWeight.Medium, color = Palette.secondary)
            }
            if (waiting) {
                Text("Waiting for at least 1 leg", fontSize = 15.sp, color = Palette.secondary)
            } else {
                for (r in rows) key(r.id) {
                    Row(Modifier.fillMaxWidth().height(20.dp), verticalAlignment = Alignment.CenterVertically) {
                        FitText(r.name, 15.sp, Modifier.weight(1f), minScale = 0.7f, weight = if (r.bold) FontWeight.SemiBold else null)
                        Spacer(Modifier.width(12.dp))
                        Text(String.format(Locale.US, "%.1f %%", r.p * 100), fontSize = 15.sp, style = Mono, maxLines = 1)
                    }
                }
            }
        }
    }
}

/**
 * How likely each stop pattern is, given the stops so far, collapsed as psf-view does:
 * patterns of the same route and direction (however many ways of stopping it has) make one
 * row, their probabilities added. Northbound first; within a direction, routes in
 * alphabetical order, then Unknown (the all-stations fallback, for a train the timetable
 * doesn't have). A row the most likely one beats by [StopPattern.RULED_OUT] to 1 or more is
 * probably not it, and is not in bold.
 */
@Composable
private fun PatternsCard(belief: Belief) {
    class PatternRow(val id: String, val name: String, val unknown: Boolean, val northbound: Boolean, var p: Double)
    val out = ArrayList<PatternRow>()
    for (pat in belief.patterns) {
        val (id, name) = StopPattern.row(pat.route, pat.isUnknown, pat.southbound)
        val i = out.indexOfFirst { it.id == id }
        if (i >= 0) out[i].p += pat.p else out.add(PatternRow(id, name, pat.isUnknown, !pat.southbound, pat.p))
    }
    val collator = java.text.Collator.getInstance()
    val rows = out.sortedWith { a, b ->
        when {
            a.northbound != b.northbound -> if (a.northbound) -1 else 1
            a.unknown != b.unknown -> if (!a.unknown) -1 else 1
            else -> collator.compare(a.name, b.name)
        }
    }
    val best = rows.maxOfOrNull { it.p } ?: 0.0
    ProbabilityTable("Stop pattern", waitingForLeg(belief) || belief.patterns.isEmpty(),
        rows.map { ProbabilityRow(it.id, it.name, it.p, it.p * StopPattern.RULED_OUT > best) })
}

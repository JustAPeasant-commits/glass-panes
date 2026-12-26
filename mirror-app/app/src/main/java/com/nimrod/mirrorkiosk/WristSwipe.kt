package com.nimrod.mirrorkiosk

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The fork's gesture engine, pose-based (pure, unit-tested; fed from the body points PoseCheck already finds).
 *
 * The old engine sees only where the camera's changed squares sit on average, so an arm is averaged in with the body and the room,
 * and its distances are shares of the picture, so standing further back makes every swipe "too short". This one follows the
 * wrists themselves and measures in the person's own shoulder widths:
 *
 * - a swipe is a wrist that travels sideways at least [Config.travel] shoulder widths within [Config.maxMs], held up (above the
 *   hips), while the shoulders themselves stay put (so walking past, or stepping aside, is not a swipe);
 * - the arm coming back (the other way, soon after, starting near where the swipe ended) does not count;
 * - a hand raised above the head and held [Config.holdMs] is a "raise" (left or right hand), and both at once "both_up".
 *
 * Positions are thousandths of the upright picture, as [PoseLogic.Pose] gives them scaled; scores 0..1.
 */
class WristSwipe(val config: Config = Config()) {
    data class Config(
        val travel: Float = 1.1f,        // shoulder widths a wrist must cross
        val maxMs: Long = 1200,          // within this long
        val minLooks: Int = 2,           // pose looks that saw the stroke
        val bodyDrift: Float = 0.5f,     // shoulders may move at most this many shoulder widths meanwhile
        val minScore: Float = 0.3f,
        val refractoryMs: Long = 500,    // after a swipe, nothing for this long
        val returnMs: Long = 1200,       // the arm coming back within this long, the other way, does not count
        val holdMs: Long = 800,          // a raised hand held this long is a "raise"
    )

    /** One pose look: 17 MoveNet points (u, v in thousandths of the upright picture; score 0..1). */
    class Look(val ms: Long, val u: FloatArray, val v: FloatArray, val score: FloatArray)

    /** What came of a look: null, or a gesture word ("swipe_+", "swipe_-": along the picture's u axis; "raise_l", "raise_r", "both_up"). */
    data class Event(val ms: Long, val gesture: String, val travelSw: Float = 0f, val durMs: Long = 0)

    private class Sample(val ms: Long, val u: Float, val shoulderU: Float)
    private val trail = arrayOf(ArrayDeque<Sample>(), ArrayDeque<Sample>())   // left wrist (9), right wrist (10)
    private var sw = 0f                      // shoulder width, eased
    private var lastSwipeMs = Long.MIN_VALUE / 2
    private var lastSwipeDir = 0
    private val raisedSince = longArrayOf(-1, -1)
    private var raiseFired = BooleanArray(2)
    private var bothFired = false
    val rejects = linkedMapOf("short" to 0, "drift" to 0, "return" to 0, "refractory" to 0)

    companion object {
        const val NOSE = 0; const val L_SH = 5; const val R_SH = 6; const val L_WR = 9; const val R_WR = 10; const val L_HIP = 11; const val R_HIP = 12
    }

    fun update(l: Look): Event? {
        val c = config
        if (l.score[L_SH] < c.minScore || l.score[R_SH] < c.minScore) { clear(); return null }
        val w = abs(l.u[L_SH] - l.u[R_SH])
        if (w < 20f) { clear(); return null }                         // side-on or tiny: not someone facing the mirror
        sw = if (sw == 0f) w else sw * 0.8f + w * 0.2f
        val shU = (l.u[L_SH] + l.u[R_SH]) / 2f
        val shV = (l.v[L_SH] + l.v[R_SH]) / 2f
        val hipV = if (l.score[L_HIP] >= c.minScore && l.score[R_HIP] >= c.minScore) (l.v[L_HIP] + l.v[R_HIP]) / 2f else shV + 2.5f * sw

        raise(l, shV)?.let { return it }

        var best: Event? = null
        for ((i, k) in intArrayOf(L_WR, R_WR).withIndex()) {
            val t = trail[i]
            val up = l.score[k] >= c.minScore && l.v[k] < hipV
            if (!up) { t.clear(); continue }
            t.addLast(Sample(l.ms, l.u[k], shU))
            while (t.isNotEmpty() && l.ms - t.first().ms > c.maxMs) t.removeFirst()
            if (t.size < c.minLooks) continue
            // the furthest the wrist got from any earlier point of the window, either way
            var bestTravel = 0f; var from: Sample? = null
            for (s in t) { val d = l.u[k] - s.u; if (abs(d) > abs(bestTravel)) { bestTravel = d; from = s } }
            val f = from ?: continue
            val travelSw = abs(bestTravel) / sw
            if (travelSw < c.travel) continue
            if (abs(shU - f.shoulderU) / sw > c.bodyDrift) { rejects["drift"] = rejects["drift"]!! + 1; t.clear(); continue }
            val dir = if (bestTravel > 0) 1 else -1
            t.clear()
            if (l.ms - lastSwipeMs < c.refractoryMs) { rejects["refractory"] = rejects["refractory"]!! + 1; continue }
            if (dir == -lastSwipeDir && l.ms - lastSwipeMs < c.returnMs) { rejects["return"] = rejects["return"]!! + 1; lastSwipeDir = 0; continue }
            lastSwipeMs = l.ms; lastSwipeDir = dir
            best = Event(l.ms, if (dir > 0) "swipe_+" else "swipe_-", travelSw, l.ms - f.ms)
        }
        return best
    }

    /** A hand held above the head (above the nose, or a shoulder width above the shoulders when the face isn't found). */
    private fun raise(l: Look, shV: Float): Event? {
        val c = config
        val top = if (l.score[NOSE] >= c.minScore) l.v[NOSE] else shV - sw
        val up = BooleanArray(2)
        for ((i, k) in intArrayOf(L_WR, R_WR).withIndex()) {
            up[i] = l.score[k] >= c.minScore && l.v[k] < top
            if (!up[i]) { raisedSince[i] = -1; raiseFired[i] = false } else if (raisedSince[i] < 0) raisedSince[i] = l.ms
        }
        if (!(up[0] && up[1])) bothFired = false
        if (up[0] && up[1] && !bothFired && min(l.ms - raisedSince[0], l.ms - raisedSince[1]) >= c.holdMs) {
            bothFired = true; raiseFired[0] = true; raiseFired[1] = true
            return Event(l.ms, "both_up")
        }
        for (i in 0..1) if (up[i] && !up[1 - i] && !raiseFired[i] && l.ms - raisedSince[i] >= c.holdMs) {
            raiseFired[i] = true
            return Event(l.ms, if (i == 0) "raise_l" else "raise_r")
        }
        return null
    }

    private fun clear() { trail[0].clear(); trail[1].clear(); raisedSince[0] = -1; raisedSince[1] = -1 }
}

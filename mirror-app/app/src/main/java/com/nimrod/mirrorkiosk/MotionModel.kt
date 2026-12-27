package com.nimrod.mirrorkiosk

import android.content.Context
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * The fork's trained swipe engine (Dec 27). It replaces SwipeLogic's hand-written rules when "swipe_engine" is "model" (the fork's
 * default).
 *
 * Every camera look gives the 32 x 24 squares that changed (the same test Research.maskHex records). A stroke is a run of looks in
 * which at least [minSq] squares changed, ended by two quiet looks. When a stroke ends, its features (how long, how much changed,
 * where the changes' middle went along both picture axes, its fastest sweep) go into two small logistic models trained on Ben's
 * prompted recordings (tools/gesture-bench/train_motion.py, which computes the same features): "was that a swipe" and "left or
 * right". The model file is assets/gesture/motion_model.json.
 *
 * Kept in step with train_motion.py: any change to the features here must be made there too, and the model retrained.
 */
class MotionModel(private val swipe: Lr, private val left: Lr?, val minSq: Int) {

    class Lr(val mu: DoubleArray, val sd: DoubleArray, val w: DoubleArray, val b: Double) {
        fun p(x: DoubleArray): Double {
            var z = b
            for (j in w.indices) z += w[j] * (x[j] - mu[j]) / sd[j]
            return 1.0 / (1.0 + exp(-z.coerceIn(-30.0, 30.0)))
        }
    }

    /** One look of a stroke: when, how many squares changed, and their middle (0..1 across the grid's columns and rows). */
    class Look(val t: Long, val n: Int, val cx: Double, val cy: Double)

    /** A finished stroke the models judged: [swipe] its swipe probability, [left] the probability it went to the person's left. */
    class Verdict(val swipe: Double, val left: Double, val looks: Int, val ms: Long)

    private val cur = ArrayList<Look>()
    private var quiet = 0

    /** Feed one look ([on]: the changed squares, row by row). A Verdict when a stroke just ended, else null. */
    fun update(t: Long, on: BooleanArray): Verdict? {
        var n = 0; var sx = 0.0; var sy = 0.0
        for (i in on.indices) if (on[i]) { n++; sx += i % GW; sy += i / GW }
        if (n >= minSq) {
            cur.add(Look(t, n, sx / n / (GW - 1), sy / n / (GH - 1)))
            quiet = 0
            if (cur.size >= MAX_LOOKS) return finish()
            return null
        }
        if (cur.isEmpty()) return null
        quiet++
        return if (quiet >= 2) finish() else null
    }

    fun reset() { cur.clear(); quiet = 0 }

    private fun finish(): Verdict? {
        val s = ArrayList(cur); cur.clear(); quiet = 0
        if (s.size < 2) return null
        val f = features(s)
        return Verdict(swipe.p(f), left?.p(f) ?: 0.0, s.size, s.last().t - s.first().t)
    }

    companion object {
        const val GW = MotionFeatures.GW
        const val GH = MotionFeatures.GH
        const val MAX_LOOKS = 120

        /** The same numbers as train_motion.py's feats(), in the same order. */
        fun features(s: List<Look>): DoubleArray {
            val n = s.size
            val third = max(1, n / 3)
            val f = ArrayList<Double>(24)
            f += n.toDouble(); f += (s.last().t - s.first().t) / 1000.0
            f += s.sumOf { it.n }.toDouble() / n; f += s.maxOf { it.n }.toDouble() / (GW * GH)
            for (axis in 0..1) {
                val v = s.map { if (axis == 0) it.cx else it.cy }
                val early = v.take(third).sum() / third; val late = v.takeLast(third).sum() / third
                val mx = v.maxOrNull()!!; val mn = v.minOrNull()!!
                f += v[0]; f += v[n - 1]; f += v[n - 1] - v[0]; f += mx - mn; f += late - early
                f += v[min(n - 1, max(1, n / 2))] - v[0]
                val vel = if (n > 2) (0 until n - 2).map { i -> (v[i + 2] - v[i]) / max(0.05, (s[i + 2].t - s[i].t) / 1000.0) } else listOf(0.0)
                var fast = vel[0]; for (x in vel) if (abs(x) > abs(fast)) fast = x
                f += fast; f += vel.maxOrNull()!!; f += vel.minOrNull()!!
                f += (v.indexOf(mx) - v.indexOf(mn)).toDouble() / n
            }
            return f.toDoubleArray()
        }

        /** The changed squares, exactly as Research.maskHex tests them (the room's overall shift taken out first). */
        fun changed(prev: IntArray, cur: IntArray, thr: Int, mask: BooleanArray?): BooleanArray {
            var shift = 0
            for (i in cur.indices) shift += cur[i] - prev[i]
            shift /= maxOf(1, cur.size)
            return BooleanArray(cur.size) { i -> (mask == null || mask[i]) && abs(cur[i] - prev[i] - shift) > thr }
        }

        private fun lr(o: JSONObject?): Lr? {
            if (o == null) return null
            fun arr(k: String): DoubleArray { val a = o.getJSONArray(k); return DoubleArray(a.length()) { a.getDouble(it) } }
            return Lr(arr("mu"), arr("sd"), arr("w"), o.getDouble("b"))
        }

        /** The bundled model, or null when it is missing or unreadable (swipes then fall back to the rules). */
        fun load(ctx: Context): MotionModel? = try {
            val o = JSONObject(ctx.assets.open("gesture/motion_model.json").bufferedReader().use { it.readText() })
            val m = o.getJSONObject("model")
            MotionModel(lr(m.getJSONObject("swipe"))!!, lr(m.optJSONObject("left")), o.getInt("min_sq"))
        } catch (e: Throwable) {
            Kiosk.log("gesture", "motion model did not load (" + e.javaClass.simpleName + "); swipes use the rules")
            null
        }
    }
}

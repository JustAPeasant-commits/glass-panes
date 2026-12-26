package com.nimrod.mirrorkiosk

import android.content.Context

/**
 * Gesture research recorder (fork, off by default): richer numbers for designing the new gesture engine.
 *
 * While on (GET /gesture/research?on=1), every camera look adds one row: the time, which of the 32 x 24 motion squares changed
 * (a bit mask of change only, no brightness, so no picture), and the newest body points the pose model found (17 points: upright
 * position in thousandths and score in hundredths), taken as often as the model keeps up. Rows stay in memory only, newest
 * [KEPT], read with GET /gesture/rich?from=N. A raised hand adds "hand" and its 21 finger points (HandCheck). While on, the camera
 * runs 640 wide so fingers have pixels. Turning it off frees the rows and the hand model and puts the camera size back.
 */
object Research {
    const val KEPT = 20000
    const val PAGE = 300
    private val rows = arrayOfNulls<String>(KEPT)
    private var seen = 0L
    private var lastPoseMs = 0L
    private var lastHandMs = 0L
    @Volatile var on = false; private set

    fun set(ctx: Context, enable: Boolean) {
        synchronized(this) { on = enable; if (!enable) { java.util.Arrays.fill(rows, null); seen = 0 } }
        if (enable) PoseCheck.warm(ctx) else HandCheck.close()
        // fingers need more pixels than motion does: 640 wide while recording, the saved size again after
        Presence.useWidth(ctx, if (enable) 640 else 0)
        Kiosk.log("gesture", "research recorder " + if (enable) "on" else "off")
    }

    /** The changed squares as hex, 768 bits (row by row, the camera's own grid orientation). */
    fun maskHex(prev: IntArray, cur: IntArray, thr: Int, mask: BooleanArray?): String {
        var shift = 0
        for (i in cur.indices) shift += cur[i] - prev[i]
        shift /= maxOf(1, cur.size)
        val sb = StringBuilder(cur.size / 4)
        var nib = 0
        for (i in cur.indices) {
            val moved = (mask == null || mask[i]) && kotlin.math.abs(cur[i] - prev[i] - shift) > thr
            nib = (nib shl 1) or (if (moved) 1 else 0)
            if (i % 4 == 3) { sb.append("0123456789abcdef"[nib]); nib = 0 }
        }
        return sb.toString()
    }

    /** Called for each look while on. Asks the pose model for a fresh look when it is free. Presence's thread. */
    fun look(ctx: Context, nv21: ByteArray, w: Int, h: Int, rot: Int, now: Long, prev: IntArray, cur: IntArray, thr: Int, mask: BooleanArray?) {
        if (!on) return
        PoseCheck.research(ctx, nv21, w, h, rot)
        val sb = StringBuilder(220)
        sb.append('[').append(now and 0x7fffffff).append(",\"").append(maskHex(prev, cur, thr, mask)).append('"')
        val p = PoseCheck.lastPose
        val pm = PoseCheck.lastPoseMs
        if (p != null && pm != lastPoseMs) {
            lastPoseMs = pm
            sb.append(",[").append(pm and 0x7fffffff).append(',').append(PoseCheck.lastMs)
            for (k in 0 until 17) {
                sb.append(',').append((p.u[k] * 1000f / p.uw).toInt()).append(',').append((p.v[k] * 1000f / p.uh).toInt())
                    .append(',').append((p.score[k] * 100f).toInt())
            }
            sb.append(']')
        }
        val hr = HandCheck.lastRow
        val hm = HandCheck.lastRowMs
        if (hr != null && hm != lastHandMs) { lastHandMs = hm; sb.append(",\"hand\",").append(hr) }
        sb.append(']')
        synchronized(this) { rows[(seen % KEPT).toInt()] = sb.toString(); seen++ }
    }

    @Synchronized fun json(from: Long): String {
        val oldest = maxOf(0L, seen - KEPT)
        val start = from.coerceIn(oldest, seen)
        val end = minOf(seen, start + PAGE)
        val body = (start until end).joinToString(",") { n -> rows[(n % KEPT).toInt()] ?: "[]" }
        return "{\"on\":$on,\"columns\":[\"t_ms\",\"mask\",\"pose:[t_ms,model_ms,17x(u,v,score)]\",\"hand\",\"[t_ms,side,crop_px,presence,handed,ms,21x(u,v)]\"],\"grid\":[" +
            MotionFeatures.GW + "," + MotionFeatures.GH + "],\"oldest\":$oldest,\"from\":$start,\"next\":$end,\"total\":$seen,\"rows\":[$body]}"
    }
}

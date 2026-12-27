package com.nimrod.mirrorkiosk

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Gesture research (fork): finger points for a raised hand, for the trained gesture model.
 *
 * The body model (PoseCheck) finds the wrist and elbow; a square round the hand, just past the wrist along the forearm, is read by
 * MediaPipe's hand landmark model (hand_landmark_lite.tflite, Apache-2.0, 224 x 224 RGB in 0..1), which gives 21 hand points.
 * Only numbers leave this object: where the points are, how sure the model is, and how many camera pixels the hand square covered
 * (which says whether the camera picture is big enough to read fingers). No picture is kept.
 */
object HandCheck {
    const val SIZE = 224
    private const val L_ELBOW = 7; private const val R_ELBOW = 8

    private var interp: Interpreter? = null
    @Volatile private var opening = false
    private val input = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val landmarks = Array(1) { FloatArray(63) }
    private val presence = Array(1) { FloatArray(1) }
    private val handed = Array(1) { FloatArray(1) }
    private val world = Array(1) { FloatArray(63) }
    private var outIdx = intArrayOf(0, 1, 2, 3)     // landmarks, presence, handedness, world, by output tensor name

    /** The newest hand look: "[t_ms,side,crop_px,presence%,handed%,ms,21x(u,v)]" in thousandths of the upright picture, or null. */
    @Volatile var lastRow: String? = null; private set
    @Volatile var lastRowMs = 0L; private set
    private var turn = 0

    /** Load on the caller's thread (PoseCheck's worker). False when it can't. */
    private fun ready(ctx: Context): Boolean {
        if (interp != null) return true
        if (opening) return false
        opening = true
        return try {
            val bytes = ctx.assets.open("probe/hand_landmark_lite.tflite").use { it.readBytes() }
            val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply { put(bytes); rewind() }
            val i = Interpreter(model, Interpreter.Options().setNumThreads(1).setUseXNNPACK(true))
            val names = (0 until i.outputTensorCount).map { i.getOutputTensor(it).name() }
            val want = listOf("Identity", "Identity_1", "Identity_2", "Identity_3")
            if (want.all { it in names }) outIdx = IntArray(4) { names.indexOf(want[it]) }
            interp = i
            Kiosk.log("gesture", "hand check: model loaded")
            true
        } catch (e: Throwable) {
            Kiosk.log("gesture", "hand check: the model did not load (" + e.javaClass.simpleName + ")")
            false
        } finally { opening = false }
    }

    fun close() { synchronized(this) { try { interp?.close() } catch (e: Throwable) { }; interp = null; lastRow = null } }

    /**
     * Read one raised hand of [pose] in the frame the worker owns (PoseCheck's worker thread, right after the body look). A hand
     * counts as raised when its wrist is above its elbow; with both raised they take turns.
     */
    fun look(ctx: Context, nv21: ByteArray, w: Int, h: Int, rot: Int, pose: PoseLogic.Pose) {
        val sides = listOf(0, 1).filter { s ->
            val wr = PoseLogic.L_WRIST + s; val el = L_ELBOW + s
            pose.ok(wr) && pose.ok(el) && pose.v[wr] < pose.v[el]
        }
        if (sides.isEmpty() || !ready(ctx)) return
        val side = sides[turn++ % sides.size]
        val wr = PoseLogic.L_WRIST + side; val el = L_ELBOW + side
        val dx = pose.u[wr] - pose.u[el]; val dy = pose.v[wr] - pose.v[el]
        val fore = max(6f, sqrt(dx * dx + dy * dy))
        // the hand is about half a forearm past the wrist; the square is wide enough for spread fingers
        val cx = pose.u[wr] + dx * 0.55f; val cy = pose.v[wr] + dy * 0.55f
        val sideLen = fore * 1.4f
        val crop = PoseLogic.Crop(cx - sideLen / 2, cy - sideLen / 2, sideLen)
        synchronized(this) {
            val i = interp ?: return
            val t0 = System.nanoTime()
            fill(nv21, w, h, rot, crop)
            val outs = HashMap<Int, Any>()
            outs[outIdx[0]] = landmarks; outs[outIdx[1]] = presence; outs[outIdx[2]] = handed; outs[outIdx[3]] = world
            i.runForMultipleInputsOutputs(arrayOf<Any>(input), outs)
            val ms = ((System.nanoTime() - t0) / 1_000_000).toInt()
            val sb = StringBuilder(300)
            sb.append('[').append(Kiosk.mono() and 0x7fffffff).append(',').append(if (side == 0) "\"l\"" else "\"r\"")
                .append(',').append(sideLen.toInt())
                .append(',').append((presence[0][0] * 100f).toInt()).append(',').append((handed[0][0] * 100f).toInt()).append(',').append(ms)
            for (k in 0 until 21) {
                val u = crop.left + landmarks[0][k * 3] / SIZE * crop.side
                val v = crop.top + landmarks[0][k * 3 + 1] / SIZE * crop.side
                sb.append(',').append((u * 1000f / pose.uw).toInt()).append(',').append((v * 1000f / pose.uh).toInt())
            }
            sb.append(']')
            lastRow = sb.toString(); lastRowMs = Kiosk.mono()
        }
    }

    /** The square [crop] of the upright picture, scaled to SIZE x SIZE, as RGB floats 0..1 (black outside the picture). */
    private fun fill(nv21: ByteArray, w: Int, h: Int, rot: Int, crop: PoseLogic.Crop) {
        val (uw, uh) = PoseLogic.upright(w, h, rot)
        val step = crop.side / SIZE
        val (lo, gain) = PoseLogic.levels(nv21, w, h, rot, crop, SIZE)
        input.rewind()
        for (j in 0 until SIZE) {
            val v = floor(crop.top + (j + 0.5f) * step).toInt()
            for (i in 0 until SIZE) {
                val u = floor(crop.left + (i + 0.5f) * step).toInt()
                if (u < 0 || v < 0 || u >= uw || v >= uh) { input.putFloat(0f); input.putFloat(0f); input.putFloat(0f); continue }
                val (x, y) = PoseLogic.toCamera(u, v, w, h, rot)
                val yy = ((nv21[y * w + x].toInt() and 0xff) - lo) * gain
                val uvAt = w * h + (y shr 1) * w + (x and 1.inv())
                val vv = ((nv21.getOrElse(uvAt) { -128 }.toInt() and 0xff) - 128) * gain
                val cu = ((nv21.getOrElse(uvAt + 1) { -128 }.toInt() and 0xff) - 128) * gain
                val c = max(0f, yy)
                input.putFloat(unit(c + 1.596f * vv)); input.putFloat(unit(c - 0.392f * cu - 0.813f * vv)); input.putFloat(unit(c + 2.017f * cu))
            }
        }
        input.rewind()
    }

    private fun unit(v: Float) = min(255f, max(0f, v)) / 255f
}

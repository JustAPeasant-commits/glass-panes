package com.nimrod.mirrorkiosk

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** The app's features and model match train_motion.py's (fixture written by the script from Ben's prompted-1 recording). */
class MotionModelTest {
    private fun lr(o: JSONObject): MotionModel.Lr {
        fun arr(k: String): DoubleArray { val a = o.getJSONArray(k); return DoubleArray(a.length()) { a.getDouble(it) } }
        return MotionModel.Lr(arr("mu"), arr("sd"), arr("w"), o.getDouble("b"))
    }

    @Test fun featuresAndProbabilitiesMatchTheTrainingScript() {
        val fx = JSONArray(javaClass.classLoader!!.getResource("motion_model_fixture.json")!!.readText())
        val model = JSONObject(File("src/main/assets/gesture/motion_model.json").readText()).getJSONObject("model")
        val sw = lr(model.getJSONObject("swipe")); val left = lr(model.getJSONObject("left"))
        for (k in 0 until fx.length()) {
            val o = fx.getJSONObject(k)
            val looks = o.getJSONArray("looks").let { a -> (0 until a.length()).map { i -> val r = a.getJSONArray(i)
                MotionModel.Look(r.getLong(0), r.getInt(1), r.getDouble(2), r.getDouble(3)) } }
            val f = MotionModel.features(looks)
            val want = o.getJSONArray("features")
            assertEquals("feature count", want.length(), f.size)
            for (j in f.indices) assertEquals("stroke $k feature $j", want.getDouble(j), f[j], 1e-9)
            assertEquals(o.getDouble("swipe"), sw.p(f), 1e-9)
            assertEquals(o.getDouble("left"), left.p(f), 1e-9)
        }
    }

    @Test fun strokeEndsAfterTwoQuietLooks() {
        val m = MotionModel(MotionModel.Lr(DoubleArray(24), DoubleArray(24) { 1.0 }, DoubleArray(24), 0.0), null, 8)
        val on = BooleanArray(768) { it in 300..320 }
        val off = BooleanArray(768)
        assertEquals(null, m.update(0, on)); assertEquals(null, m.update(100, on)); assertEquals(null, m.update(200, off))
        val v = m.update(300, off)
        assertEquals(2, v!!.looks)
    }
}

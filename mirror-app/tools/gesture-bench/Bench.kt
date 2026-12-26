package com.nimrod.mirrorkiosk
import java.io.File

/** Bench: replay a recording (columns/rows JSON) through SwipeLogic. Minimal JSON row parser. */
fun main(args: Array<String>) {
    val text = File(args[0]).readText()
    val sens = args.getOrElse(1) { "normal" }
    val rowsPart = text.substringAfter("\"rows\":[").substringBeforeLast("]")
    val rows = Regex("\\[([-0-9,\\s]+)\\]").findAll(rowsPart).map { m -> m.groupValues[1].split(",").map { it.trim().toInt() }.toIntArray() }.toList()
    val r = SwipeReplay.run(rows, SwipeLogic.Tuning(sensitivity = sens))
    println("rows=${rows.size} swipes=${r.events.size} byResult=${r.byResult}")
    r.records.take(40).forEach { println("  ${it.ms} ${it.detector} ${it.result} dir=${it.dir} travel=${it.travel} dur=${it.durMs}") }
}

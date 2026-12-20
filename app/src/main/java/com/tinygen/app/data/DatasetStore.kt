package com.tinygen.app.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.tinygen.app.ml.Sample
import com.tinygen.app.ml.Tok
import java.io.File
import java.util.UUID
import kotlin.math.min

/**
 * Your own training images. Each image is center-cropped and stored at 64x64
 * (PNG) with a one-line caption; it is resampled to the model resolution when
 * training starts.
 */
class DatasetStore(private val ctx: Context) {
    class Item(val id: String, caption: String) {
        var caption: String = caption
    }

    private val dir = File(ctx.filesDir, "dataset").apply { mkdirs() }
    private val index = File(dir, "index.tsv")

    private fun clean(s: String) = s.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').trim()

    fun list(): List<Item> {
        if (!index.exists()) return emptyList()
        return index.readLines().mapNotNull { line ->
            val p = line.split('\t', limit = 2)
            if (p.isNotEmpty() && File(dir, p[0] + ".png").exists()) Item(p[0], p.getOrElse(1) { "" }) else null
        }
    }

    fun saveIndex(items: List<Item>) {
        val tmp = File(dir, "index.tsv.tmp")
        tmp.writeText(items.joinToString("\n") { it.id + "\t" + clean(it.caption) })
        if (!tmp.renameTo(index)) {
            index.delete()
            tmp.renameTo(index)
        }
    }

    /** Decodes, center-crops and stores one picked image. Returns null if it can't be read. */
    fun add(uri: Uri, caption: String): Item? {
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
            var sample = 1
            while (min(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 128) sample *= 2
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val bmp = ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
                ?: return null
            val s = min(bmp.width, bmp.height)
            val square = Bitmap.createBitmap(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s)
            val small = Bitmap.createScaledBitmap(square, 64, 64, true)
            val id = UUID.randomUUID().toString().take(12)
            File(dir, "$id.png").outputStream().use { small.compress(Bitmap.CompressFormat.PNG, 100, it) }
            Item(id, clean(caption))
        } catch (e: Exception) {
            null
        }
    }

    fun remove(id: String) {
        File(dir, "$id.png").delete()
    }

    fun clear() {
        dir.listFiles()?.forEach { it.delete() }
    }

    fun thumb(id: String): Bitmap? = BitmapFactory.decodeFile(File(dir, "$id.png").absolutePath)

    /** Training samples at the model's resolution. */
    fun loadSamples(res: Int): List<Sample> {
        val out = ArrayList<Sample>()
        for (item in list()) {
            val src = thumb(item.id) ?: continue
            val bmp = if (res == 64) src else Bitmap.createScaledBitmap(src, res, res, true)
            val px = IntArray(res * res)
            bmp.getPixels(px, 0, res, 0, 0, res, res)
            val x = FloatArray(res * res * 3)
            for (i in px.indices) {
                val c = px[i]
                x[i * 3] = ((c shr 16) and 255) / 255f
                x[i * 3 + 1] = ((c shr 8) and 255) / 255f
                x[i * 3 + 2] = (c and 255) / 255f
            }
            out.add(Sample(x, Tok.parse(item.caption), item.caption))
        }
        return out
    }
}

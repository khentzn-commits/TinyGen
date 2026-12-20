package com.tinygen.app.ui

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.net.Uri
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.widget.Toast
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import com.tinygen.app.data.DatasetStore
import com.tinygen.app.ml.Sample
import com.tinygen.app.ml.Synthetic
import com.tinygen.app.ml.Tok
import com.tinygen.app.ml.TinyGen
import com.tinygen.app.ml.Trainer
import java.io.File
import java.util.concurrent.Executors
import kotlin.concurrent.thread

class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val ctx = app.applicationContext
    private val main = Handler(Looper.getMainLooper())
    val store = DatasetStore(ctx)
    private val modelFile = File(ctx.filesDir, "model.tgm")
    private val genExec = Executors.newSingleThreadExecutor()

    // ---- model
    var model by mutableStateOf<TinyGen?>(null)
        private set
    var modelSteps by mutableIntStateOf(0)
        private set
    var loading by mutableStateOf(true)
        private set
    var status by mutableStateOf("")

    // ---- create tab state (kept here so it survives tab switches)
    var prompt by mutableStateOf("red circle on blue")
    var negative by mutableStateOf("")
    var morphTarget by mutableStateOf("blue square on red")
    var seedText by mutableStateOf("")
    var guidance by mutableFloatStateOf(3f)
    var creativity by mutableFloatStateOf(0.4f)
    var count by mutableIntStateOf(4)
    var generating by mutableStateOf(false)
        private set
    var resultCols by mutableIntStateOf(2)
        private set
    val results = mutableStateListOf<Bitmap>()

    // ---- train tab state
    var steps by mutableFloatStateOf(2000f)
    var batch by mutableFloatStateOf(16f)
    var lr by mutableFloatStateOf(0.002f)
    var beta by mutableFloatStateOf(1.0f)
    var threads by mutableFloatStateOf(Runtime.getRuntime().availableProcessors().coerceIn(1, 4).toFloat())
    var useBuiltin by mutableStateOf(true)
    var flip by mutableStateOf(false)
    var training by mutableStateOf(false)
        private set
    var progress by mutableFloatStateOf(0f)
        private set
    var loss by mutableFloatStateOf(0f)
        private set
    var speed by mutableFloatStateOf(0f)
        private set
    val lossHistory = mutableStateListOf<Float>()
    @Volatile private var stopFlag = false

    // ---- data tab state
    val items = mutableStateListOf<DatasetStore.Item>()

    init {
        items.addAll(store.list())
        if (items.isNotEmpty()) useBuiltin = false
        thread(name = "load-model") {
            var note = ""
            val m = try {
                if (modelFile.exists()) TinyGen.load(modelFile) else TinyGen(32)
            } catch (e: Throwable) {
                note = "Saved model could not be loaded, started a new one."
                TinyGen(32)
            }
            main.post {
                model = m
                modelSteps = m.steps
                if (note.isNotEmpty()) status = note
                loading = false
            }
        }
    }

    private fun toast(msg: String) {
        main.post { Toast.makeText(ctx, msg, Toast.LENGTH_SHORT).show() }
    }

    private fun toBitmap(px: IntArray, res: Int): Bitmap =
        Bitmap.createBitmap(px, res, res, Bitmap.Config.ARGB_8888)

    private fun seedValue(): Long = seedText.trim().toLongOrNull() ?: System.nanoTime()

    // ------------------------------------------------------------- generation

    fun generate() {
        val m = model ?: return
        if (generating) return
        generating = true
        val pos = Tok.parse(prompt)
        val neg = Tok.parse(negative)
        val g = guidance
        val t = creativity
        val n = count
        val seed = seedValue()
        genExec.execute {
            try {
                val bmps = (0 until n).map { i -> toBitmap(m.generate(pos, neg, g, t, seed + i), m.res) }
                main.post {
                    results.clear()
                    results.addAll(bmps)
                    resultCols = 2
                    generating = false
                }
            } catch (e: Throwable) {
                main.post { status = "Generation failed: ${e.message}"; generating = false }
            }
        }
    }

    fun morph() {
        val m = model ?: return
        if (generating) return
        generating = true
        val a = Tok.parse(prompt)
        val b = Tok.parse(morphTarget)
        val neg = Tok.parse(negative)
        val g = guidance
        val t = creativity
        val seed = seedValue()
        genExec.execute {
            try {
                val frames = m.morph(a, b, neg, g, t, seed, 6).map { toBitmap(it, m.res) }
                main.post {
                    results.clear()
                    results.addAll(frames)
                    resultCols = 3
                    generating = false
                }
            } catch (e: Throwable) {
                main.post { status = "Morph failed: ${e.message}"; generating = false }
            }
        }
    }

    fun randomSeed() {
        seedText = (System.nanoTime() and 0xFFFFFF).toString()
    }

    fun saveToGallery(bmp: Bitmap) {
        thread(name = "save-image") {
            try {
                val big = Bitmap.createScaledBitmap(bmp, 512, 512, true)
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, "tinygen_${System.currentTimeMillis()}.png")
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/TinyGen")
                }
                val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                if (uri == null) {
                    toast("Could not save image")
                    return@thread
                }
                ctx.contentResolver.openOutputStream(uri)?.use { big.compress(Bitmap.CompressFormat.PNG, 100, it) }
                toast("Saved to Pictures/TinyGen")
            } catch (e: Throwable) {
                toast("Save failed: ${e.message}")
            }
        }
    }

    // --------------------------------------------------------------- training

    private fun addLoss(v: Float) {
        lossHistory.add(v)
        if (lossHistory.size > 240) {
            val keep = lossHistory.filterIndexed { i, _ -> i % 2 == 0 }
            lossHistory.clear()
            lossHistory.addAll(keep)
        }
    }

    fun startTraining() {
        val m = model ?: return
        if (training) return
        training = true
        stopFlag = false
        progress = 0f
        lossHistory.clear()
        status = "Preparing data…"
        val cfg = Trainer.Config(steps.toInt(), batch.toInt(), lr, beta, flip, threads.toInt(), 0.1f)
        val builtin = useBuiltin
        thread(name = "trainer") {
            try {
                val data = ArrayList<Sample>()
                data.addAll(store.loadSamples(m.res))
                if (builtin) data.addAll(Synthetic.all(m.res))
                if (data.isEmpty()) {
                    main.post { status = "Nothing to train on: add images in the Data tab or enable the built-in set." }
                    return@thread
                }
                main.post { status = "Training on ${data.size} images…" }
                val trainer = Trainer(m, data, cfg)
                val ok = trainer.run(
                    Trainer.StopFlag { stopFlag },
                    Trainer.Progress { step, l, sps ->
                        main.post {
                            progress = step / cfg.steps.toFloat()
                            loss = l
                            speed = sps
                            modelSteps = m.steps
                            if (step % 10 == 0) addLoss(l)
                        }
                    },
                    Trainer.Checkpoint { m.save(modelFile) }
                )
                m.save(modelFile)
                main.post {
                    modelSteps = m.steps
                    status = when {
                        !ok -> "Training became unstable and was stopped. Try a lower learning rate."
                        stopFlag -> "Stopped and saved."
                        else -> "Done. Open the Create tab."
                    }
                }
            } catch (e: Throwable) {
                main.post { status = "Training error: ${e.message}" }
            } finally {
                main.post { training = false }
            }
        }
    }

    fun stopTraining() {
        stopFlag = true
    }

    fun newModel(res: Int) {
        if (training) return
        loading = true
        thread(name = "new-model") {
            val m = TinyGen(res)
            modelFile.delete()
            main.post {
                model = m
                modelSteps = 0
                results.clear()
                lossHistory.clear()
                progress = 0f
                status = "New ${res}x$res model created."
                loading = false
            }
        }
    }

    fun exportModel(uri: Uri) {
        val m = model ?: return
        thread(name = "export-model") {
            try {
                m.save(modelFile)
                ctx.contentResolver.openOutputStream(uri)?.use { out ->
                    modelFile.inputStream().use { it.copyTo(out) }
                }
                toast("Model exported")
            } catch (e: Throwable) {
                toast("Export failed: ${e.message}")
            }
        }
    }

    fun importModel(uri: Uri) {
        if (training) return
        thread(name = "import-model") {
            try {
                val tmp = File(ctx.cacheDir, "import.tgm")
                ctx.contentResolver.openInputStream(uri)?.use { input ->
                    tmp.outputStream().use { input.copyTo(it) }
                }
                val m = TinyGen.load(tmp)
                m.save(modelFile)
                tmp.delete()
                main.post {
                    model = m
                    modelSteps = m.steps
                    results.clear()
                    status = "Model imported (${m.res}x${m.res}, ${m.steps} steps)."
                }
            } catch (e: Throwable) {
                toast("Not a valid TinyGen model file")
            }
        }
    }

    // ------------------------------------------------------------------- data

    fun importImages(uris: List<Uri>, caption: String) {
        thread(name = "import-images") {
            val added = uris.mapNotNull { store.add(it, caption) }
            main.post {
                items.addAll(added)
                store.saveIndex(items)
                if (added.isNotEmpty()) useBuiltin = false
            }
            toast("Added ${added.size} of ${uris.size} images")
        }
    }

    fun persistCaptions() {
        store.saveIndex(items)
    }

    fun removeItem(item: DatasetStore.Item) {
        items.remove(item)
        store.remove(item.id)
        store.saveIndex(items)
    }

    fun clearDataset() {
        items.clear()
        store.clear()
    }

    override fun onCleared() {
        stopFlag = true
        genExec.shutdown()
    }
}

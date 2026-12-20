package com.tinygen.app.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import com.tinygen.app.data.DatasetStore

@Composable
fun App(vm: AppViewModel) {
    var tab by remember { mutableIntStateOf(0) }
    val view = LocalView.current
    DisposableEffect(vm.training) {
        view.keepScreenOn = vm.training
        onDispose { view.keepScreenOn = false }
    }
    val labels = listOf("Create", "Train", "Data")
    val marks = listOf("\u2728", "\u2699", "\uD83D\uDDBC")
    Scaffold(
        bottomBar = {
            NavigationBar {
                labels.forEachIndexed { i, label ->
                    NavigationBarItem(
                        selected = tab == i,
                        onClick = { tab = i },
                        icon = { Text(marks[i]) },
                        label = { Text(label) }
                    )
                }
            }
        }
    ) { pad ->
        Box(Modifier.padding(pad).fillMaxSize()) {
            when (tab) {
                0 -> CreateScreen(vm)
                1 -> TrainScreen(vm)
                else -> DataScreen(vm)
            }
        }
    }
}

@Composable
private fun LabeledSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit,
    steps: Int = 0,
    fmt: (Float) -> String = { "%.2f".format(it) },
    enabled: Boolean = true
) {
    Column {
        Text("$label: ${fmt(value)}", style = MaterialTheme.typography.bodyMedium)
        Slider(value = value, onValueChange = onChange, valueRange = range, steps = steps, enabled = enabled)
    }
}

// ============================================================================ Create

@Composable
fun CreateScreen(vm: AppViewModel) {
    val m = vm.model
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text("Create", style = MaterialTheme.typography.headlineSmall)
        if (vm.loading || m == null) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text("Loading model\u2026")
        } else {
            if (vm.modelSteps == 0) {
                Card(Modifier.fillMaxWidth()) {
                    Text(
                        "This model is untrained, so it will only draw noise. Open the Train tab and press Start. " +
                            "The built-in shapes set trains in a few minutes.",
                        Modifier.padding(12.dp),
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
            }
            OutlinedTextField(
                value = vm.prompt,
                onValueChange = { vm.prompt = it },
                label = { Text("Prompt") },
                modifier = Modifier.fillMaxWidth()
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Button(onClick = { vm.generate() }, enabled = !vm.generating) {
                    Text(if (vm.generating) "Working\u2026" else "Generate")
                }
                OutlinedButton(onClick = { vm.morph() }, enabled = !vm.generating) { Text("Morph") }
            }
            LabeledSlider("Prompt strength", vm.guidance, 1f..8f, { vm.guidance = it })
            LabeledSlider("Variety", vm.creativity, 0f..1.5f, { vm.creativity = it })
            LabeledSlider(
                "Images", vm.count.toFloat(), 1f..6f, { vm.count = it.toInt() }, steps = 4,
                fmt = { it.toInt().toString() }
            )

            var advanced by remember { mutableStateOf(false) }
            TextButton(onClick = { advanced = !advanced }) {
                Text(if (advanced) "Hide advanced" else "Advanced")
            }
            if (advanced) {
                OutlinedTextField(
                    value = vm.negative,
                    onValueChange = { vm.negative = it },
                    label = { Text("Negative prompt (what to avoid)") },
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = vm.morphTarget,
                    onValueChange = { vm.morphTarget = it },
                    label = { Text("Morph target prompt") },
                    modifier = Modifier.fillMaxWidth()
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(
                        value = vm.seedText,
                        onValueChange = { vm.seedText = it.filter { c -> c.isDigit() }.take(12) },
                        label = { Text("Seed (blank = random)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f)
                    )
                    OutlinedButton(onClick = { vm.randomSeed() }) { Text("Roll") }
                }
                Text(
                    "Tip: weight a word with a colon, like \"red:1.5 circle on blue\". " +
                        "Morph blends from the prompt to the morph target using the same seed.",
                    style = MaterialTheme.typography.bodySmall
                )
            }

            if (vm.results.isNotEmpty()) {
                vm.results.toList().chunked(vm.resultCols).forEach { rowItems ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        rowItems.forEach { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Generated image",
                                filterQuality = FilterQuality.High,
                                modifier = Modifier
                                    .weight(1f)
                                    .aspectRatio(1f)
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable { vm.saveToGallery(bmp) }
                            )
                        }
                        repeat(vm.resultCols - rowItems.size) { Spacer(Modifier.weight(1f)) }
                    }
                }
                Text("Tap an image to save it to Pictures/TinyGen.", style = MaterialTheme.typography.bodySmall)
            }
            if (vm.status.isNotEmpty()) Text(vm.status, style = MaterialTheme.typography.bodySmall)
        }
    }
}

// ============================================================================= Train

@Composable
fun TrainScreen(vm: AppViewModel) {
    val m = vm.model
    var confirmRes by remember { mutableIntStateOf(0) }
    val exporter = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/octet-stream")
    ) { uri: Uri? -> if (uri != null) vm.exportModel(uri) }
    val importer = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? -> if (uri != null) vm.importModel(uri) }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text("Train", style = MaterialTheme.typography.headlineSmall)
        if (vm.loading || m == null) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text("Loading model\u2026")
        } else {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        "Model ${m.res}\u00D7${m.res}  \u00B7  %.1fM parameters".format(m.parameterCount() / 1e6),
                        style = MaterialTheme.typography.titleSmall
                    )
                    Text("Trained for ${vm.modelSteps} steps", style = MaterialTheme.typography.bodyMedium)
                    Text("Your images: ${vm.items.size}", style = MaterialTheme.typography.bodyMedium)
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(checked = vm.useBuiltin, onCheckedChange = { vm.useBuiltin = it }, enabled = !vm.training)
                Text("  Include built-in shapes dataset", style = MaterialTheme.typography.bodyMedium)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(checked = vm.flip, onCheckedChange = { vm.flip = it }, enabled = !vm.training)
                Text("  Mirror augmentation (not for left/right prompts)", style = MaterialTheme.typography.bodyMedium)
            }

            LabeledSlider(
                "Steps", vm.steps, 200f..6000f, { vm.steps = it }, steps = 57,
                fmt = { it.toInt().toString() }, enabled = !vm.training
            )
            LabeledSlider(
                "Batch size", vm.batch, 8f..64f, { vm.batch = it }, steps = 6,
                fmt = { it.toInt().toString() }, enabled = !vm.training
            )
            LabeledSlider(
                "Learning rate", vm.lr, 0.0005f..0.004f, { vm.lr = it },
                fmt = { "%.4f".format(it) }, enabled = !vm.training
            )
            LabeledSlider(
                "Caption focus (KL weight)", vm.beta, 0.05f..4f, { vm.beta = it },
                fmt = { "%.2f".format(it) }, enabled = !vm.training
            )
            Text(
                "Higher = follows the caption more closely, less variety. Lower = more variety, weaker prompt control.",
                style = MaterialTheme.typography.bodySmall
            )
            LabeledSlider(
                "CPU threads", vm.threads, 1f..6f, { vm.threads = it }, steps = 4,
                fmt = { it.toInt().toString() }, enabled = !vm.training
            )

            if (vm.training) {
                Button(onClick = { vm.stopTraining() }, modifier = Modifier.fillMaxWidth()) { Text("Stop and save") }
            } else {
                Button(onClick = { vm.startTraining() }, modifier = Modifier.fillMaxWidth()) { Text("Start training") }
            }
            if (vm.training || vm.progress > 0f) {
                LinearProgressIndicator(progress = { vm.progress }, modifier = Modifier.fillMaxWidth())
                val remaining = (1f - vm.progress) * vm.steps * vm.batch / vm.speed.coerceAtLeast(1f)
                Text(
                    "Loss %.2f  \u00B7  %.0f images/s".format(vm.loss, vm.speed) +
                        if (vm.training && vm.speed > 0f) "  \u00B7  about ${(remaining / 60f).toInt() + 1} min left" else "",
                    style = MaterialTheme.typography.bodySmall
                )
                LossChart(vm.lossHistory.toList(), Modifier.fillMaxWidth().height(90.dp))
            }
            if (vm.status.isNotEmpty()) Text(vm.status, style = MaterialTheme.typography.bodyMedium)
            if (vm.training) {
                Text(
                    "Keep the app open while training. The screen stays awake and progress is saved every 250 steps.",
                    style = MaterialTheme.typography.bodySmall
                )
            }

            Text("Model", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { confirmRes = 32 }, enabled = !vm.training) { Text("New 32\u00D732") }
                OutlinedButton(onClick = { confirmRes = 48 }, enabled = !vm.training) { Text("New 48\u00D748") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { exporter.launch("tinygen_model.tgm") }, enabled = !vm.training) { Text("Export") }
                OutlinedButton(
                    onClick = { importer.launch(arrayOf("*/*")) },
                    enabled = !vm.training
                ) { Text("Import") }
            }
            Text(
                "48\u00D748 gives more detail but trains about twice as slowly and uses more memory.",
                style = MaterialTheme.typography.bodySmall
            )
        }
    }

    if (confirmRes != 0) {
        AlertDialog(
            onDismissRequest = { confirmRes = 0 },
            title = { Text("Start a new ${confirmRes}\u00D7${confirmRes} model?") },
            text = { Text("This replaces the current model and its training. Export it first if you want to keep it.") },
            confirmButton = {
                TextButton(onClick = { vm.newModel(confirmRes); confirmRes = 0 }) { Text("Replace") }
            },
            dismissButton = { TextButton(onClick = { confirmRes = 0 }) { Text("Cancel") } }
        )
    }
}

@Composable
private fun LossChart(values: List<Float>, modifier: Modifier) {
    val color = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.outlineVariant
    Canvas(modifier) {
        drawLine(grid, Offset(0f, size.height), Offset(size.width, size.height), strokeWidth = 2f)
        if (values.size >= 2) {
            val hi = values.max()
            val lo = values.min()
            val range = (hi - lo).coerceAtLeast(1e-3f)
            val path = Path()
            values.forEachIndexed { i, v ->
                val x = size.width * i / (values.size - 1)
                val y = size.height * (1f - (v - lo) / range)
                if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            drawPath(path, color, style = Stroke(width = 4f))
        }
    }
}

// ============================================================================== Data

@Composable
fun DataScreen(vm: AppViewModel) {
    var picked by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var caption by remember { mutableStateOf("") }
    var confirmClear by remember { mutableStateOf(false) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            picked = uris
            caption = ""
        }
    }

    Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Your images", style = MaterialTheme.typography.headlineSmall)
        Text(
            "Add pictures and describe each one in a few words. The model learns the link between words and pictures, " +
                "so short, consistent captions work best (for example \"orange cat on sofa\").",
            style = MaterialTheme.typography.bodySmall
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { picker.launch("image/*") }) { Text("Add images") }
            if (vm.items.isNotEmpty()) OutlinedButton(onClick = { confirmClear = true }) { Text("Clear all") }
        }
        if (vm.items.isEmpty()) {
            Text("No images yet. You can still train on the built-in shapes dataset from the Train tab.")
        }
        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxSize()) {
            items(vm.items.toList(), key = { it.id }) { item -> ItemRow(vm, item) }
        }
    }

    if (picked.isNotEmpty()) {
        AlertDialog(
            onDismissRequest = { picked = emptyList() },
            title = { Text("Caption for ${picked.size} image(s)") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Applied to all of them now; you can edit each one afterwards.", style = MaterialTheme.typography.bodySmall)
                    OutlinedTextField(value = caption, onValueChange = { caption = it }, label = { Text("Caption") })
                }
            },
            confirmButton = {
                TextButton(onClick = { vm.importImages(picked, caption); picked = emptyList() }) { Text("Add") }
            },
            dismissButton = { TextButton(onClick = { picked = emptyList() }) { Text("Cancel") } }
        )
    }
    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("Remove all images?") },
            confirmButton = { TextButton(onClick = { vm.clearDataset(); confirmClear = false }) { Text("Remove") } },
            dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } }
        )
    }
}

@Composable
private fun ItemRow(vm: AppViewModel, item: DatasetStore.Item) {
    val thumb = remember(item.id) { vm.store.thumb(item.id)?.asImageBitmap() }
    var text by remember(item.id) { mutableStateOf(item.caption) }
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (thumb != null) {
            Image(
                bitmap = thumb,
                contentDescription = null,
                filterQuality = FilterQuality.None,
                modifier = Modifier.size(56.dp).clip(RoundedCornerShape(6.dp))
            )
        } else {
            Spacer(Modifier.size(56.dp))
        }
        OutlinedTextField(
            value = text,
            onValueChange = {
                text = it
                item.caption = it
                vm.persistCaptions()
            },
            singleLine = true,
            label = { Text("Caption") },
            modifier = Modifier.weight(1f)
        )
        TextButton(onClick = { vm.removeItem(item) }) { Text("Delete") }
    }
}

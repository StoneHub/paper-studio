package space.monroe.paperfoldprobe

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.lifecycleScope
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import androidx.window.layout.WindowLayoutInfo
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.PI
import kotlin.math.min

private const val PREVIEW_CLOSE_THRESHOLD_DEG = 14f
private const val MEANINGFUL_CLOSE_THRESHOLD_DEG = 36f
private const val REOPEN_TO_PREVIEW_RETURN_DEG = 10f
private const val VISUAL_FOLD_MAX_DEG = 90f

enum class FoldPaperPhase {
    Open,
    Preview,
    Committed
}

data class FoldProbeState(
    val phase: FoldPaperPhase = FoldPaperPhase.Open,
    val currentAngle: Float? = null,
    val baselineOpenAngle: Float? = null,
    val minAngleSeen: Float? = null,
    val meaningfulCloseSeen: Boolean = false,
    val sensorStatus: String = "Hinge sensor: checking"
)

class MainActivity : ComponentActivity() {
    private var foldState by mutableStateOf(FoldProbeState())
    private var postureText by mutableStateOf("unavailable")
    private var postureHint by mutableStateOf("Checking posture...")
    private var isPostureReady by mutableStateOf(false)

    private lateinit var sensorManager: SensorManager
    private var postureCollection: Job? = null

    private val hingeAngleListener by lazy {
        object : SensorEventListener {
            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

            override fun onSensorChanged(event: SensorEvent?) {
                if (event?.sensor?.type != Sensor.TYPE_HINGE_ANGLE || event.values.isEmpty()) return
                if (event.values[0].isNaN()) return

                runOnUiThread {
                    processHingeAngle(event.values[0])
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager

        startWindowPostureObservation()
        applyFoldStateFallbackReason("Hinge sensor: locating...")

        setContent {
            MaterialTheme {
                ProbeScreen(
                    state = foldState,
                    posture = postureText,
                    postureHint = postureHint,
                    isPostureReady = isPostureReady
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        startHingeAngleObservation()
    }

    override fun onPause() {
        stopHingeAngleObservation()
        super.onPause()
    }

    override fun onDestroy() {
        postureCollection?.cancel()
        stopHingeAngleObservation()
        super.onDestroy()
    }

    private fun applyFoldStateFallbackReason(message: String) {
        foldState = foldState.copy(sensorStatus = message)
    }

    private fun startWindowPostureObservation() {
        try {
            postureCollection = lifecycleScope.launch {
                WindowInfoTracker.getOrCreate(this@MainActivity)
                    .windowLayoutInfo(this@MainActivity)
                    .collectLatest { layoutInfo ->
                        applyWindowLayoutInfo(layoutInfo)
                }
            }
        } catch (error: Throwable) {
            postureText = "unavailable (${
                error.message
                    ?: "not supported"
            })"
            isPostureReady = false
            postureHint = "Posture lookup unavailable"
        }
    }

    private fun applyWindowLayoutInfo(layoutInfo: WindowLayoutInfo) {
        val feature = layoutInfo.displayFeatures.filterIsInstance<FoldingFeature>().firstOrNull()
        postureText = if (feature == null) {
            isPostureReady = false
            postureHint = "No fold feature detected"
            "no folding feature from WindowManager"
        } else {
            isPostureReady = feature.state == FoldingFeature.State.HALF_OPENED &&
                feature.orientation == FoldingFeature.Orientation.VERTICAL &&
                !feature.isSeparating
            val orientation = if (feature.orientation == FoldingFeature.Orientation.VERTICAL) {
                "vertical"
            } else {
                "horizontal"
            }

            val foldState = when (feature.state) {
                FoldingFeature.State.FLAT -> "flat"
                FoldingFeature.State.HALF_OPENED -> "half-open"
                else -> "separating"
            }

            postureHint = when {
                isPostureReady -> "Good posture: inner display / open"
                feature.state == FoldingFeature.State.HALF_OPENED -> "Posture detected, but not in inner-display orientation"
                feature.state == FoldingFeature.State.FLAT -> "Posture not ideal: open device flat"
                else -> "Posture not recognized for fold capture"
            }

            "$foldState | orientation: $orientation | separator: ${
                if (feature.isSeparating) "yes" else "no"
            }"
        }
    }

    private fun startHingeAngleObservation() {
        val sensor = sensorManager.getDefaultSensor(Sensor.TYPE_HINGE_ANGLE)
        if (sensor == null) {
            applyFoldStateFallbackReason("Hinge sensor: unavailable (TYPE_HINGE_ANGLE)")
            foldState = foldState.copy(
                phase = FoldPaperPhase.Open,
                currentAngle = null,
                baselineOpenAngle = null,
                minAngleSeen = null,
                meaningfulCloseSeen = false
            )
            return
        }
        applyFoldStateFallbackReason("Hinge sensor: active")
        sensorManager.registerListener(
            hingeAngleListener,
            sensor,
            SensorManager.SENSOR_DELAY_GAME
        )
    }

    private fun stopHingeAngleObservation() {
        if (::sensorManager.isInitialized) {
            sensorManager.unregisterListener(hingeAngleListener)
        }
    }

    private fun processHingeAngle(rawAngle: Float) {
        if (rawAngle < 0f || rawAngle.isNaN()) return

        val angle = min(rawAngle, 180f)
        val base = foldState.baselineOpenAngle
        if (base == null) {
            foldState = foldState.copy(
                currentAngle = angle,
                baselineOpenAngle = angle
            )
            return
        }

        val closedDelta = base - angle
        var next = foldState.copy(currentAngle = angle)
        var committedAngle = foldState.minAngleSeen
        var meaningful = foldState.meaningfulCloseSeen

        when (foldState.phase) {
            FoldPaperPhase.Open -> {
                if (closedDelta >= PREVIEW_CLOSE_THRESHOLD_DEG) {
                    next = next.copy(
                        phase = FoldPaperPhase.Preview,
                        minAngleSeen = angle,
                        meaningfulCloseSeen = closedDelta >= MEANINGFUL_CLOSE_THRESHOLD_DEG
                    )
                } else {
                    next = next.copy(minAngleSeen = null, meaningfulCloseSeen = false)
                }
            }

            FoldPaperPhase.Preview -> {
                committedAngle = committedAngle
                    ?.let { min(it, angle) }
                    ?: angle
                meaningful = meaningful || (base - angle >= MEANINGFUL_CLOSE_THRESHOLD_DEG)
                next = next.copy(minAngleSeen = committedAngle, meaningfulCloseSeen = meaningful)

                if (angle >= base - REOPEN_TO_PREVIEW_RETURN_DEG) {
                    if (meaningful) {
                        next = next.copy(
                            phase = FoldPaperPhase.Committed,
                            baselineOpenAngle = angle,
                            minAngleSeen = null,
                            meaningfulCloseSeen = false
                        )
                    } else {
                        next = next.copy(
                            phase = FoldPaperPhase.Open,
                            baselineOpenAngle = angle,
                            minAngleSeen = null,
                            meaningfulCloseSeen = false
                        )
                    }
                }
            }

            FoldPaperPhase.Committed -> {
                if (closedDelta >= PREVIEW_CLOSE_THRESHOLD_DEG) {
                    next = next.copy(
                        phase = FoldPaperPhase.Preview,
                        minAngleSeen = angle,
                        meaningfulCloseSeen = closedDelta >= MEANINGFUL_CLOSE_THRESHOLD_DEG
                    )
                }
            }
        }

        foldState = next
    }

    @Composable
    private fun ProbeScreen(
        state: FoldProbeState,
        posture: String,
        postureHint: String,
        isPostureReady: Boolean
    ) {
        val hasCurrentReading = state.currentAngle != null
        val isSensorActive = state.sensorStatus.startsWith("Hinge sensor: active")
        val isSensorPending = state.sensorStatus.contains("locating")
        val current = state.currentAngle ?: 0f
        val baseline = state.baselineOpenAngle ?: 0f
        val angleOffset = if (baseline == 0f) 0f else abs(baseline - current)
        val foldTarget = when (state.phase) {
            FoldPaperPhase.Open -> 0f
            FoldPaperPhase.Preview -> 0.82f
            FoldPaperPhase.Committed -> 1f
        }
        val foldAmount by animateFloatAsState(
            targetValue = foldTarget,
            label = "binary-fold-amount"
        )

        val phaseLabel = when (state.phase) {
            FoldPaperPhase.Open -> "Open"
            FoldPaperPhase.Preview -> "Preview"
            FoldPaperPhase.Committed -> "Committed"
        }

        val isWaitingForMovement = state.currentAngle == null || angleOffset <= 0.2f

        val warningText = when {
            isSensorPending -> "Checking hinge sensor"
            !isSensorActive -> "No hinge sensor available"
            !isPostureReady -> "Fallback posture: inner-display open posture recommended"
            state.phase == FoldPaperPhase.Preview -> "Creasing"
            state.phase == FoldPaperPhase.Committed -> "Fold committed"
            else -> "Align paper, then fold phone"
        }
        val warningColor = when {
            isSensorPending -> Color(0xFF8D6E00)
            !isSensorActive -> Color(0xFFD32F2F)
            !isPostureReady || isWaitingForMovement -> Color(0xFF8D6E00)
            else -> Color(0xFF2E7D32)
        }

        var paperOffsetX by remember { mutableStateOf(0f) }
        var paperOffsetY by remember { mutableStateOf(0f) }
        var userScale by remember { mutableStateOf(1f) }
        var userRotation by remember { mutableStateOf(-4f) }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(0.dp),
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                drawRect(
                    brush = Brush.verticalGradient(
                        colors = listOf(
                            Color(0xFF7E5635),
                            Color(0xFFB57C4A),
                            Color(0xFF6A4228)
                        ),
                        startY = 0f,
                        endY = size.height
                    ),
                    size = size,
                )

                repeat(22) { index ->
                    val y = index * size.height / 21f
                    drawLine(
                        color = Color(0xFF3D2416).copy(alpha = 0.12f),
                        start = Offset(0f, y + ((index * 17) % 9)),
                        end = Offset(size.width, y + ((index * 31) % 11) - 5f),
                        strokeWidth = 1.2f
                    )
                }

                val floorCenter = center.copy(y = size.height * 0.78f)
                drawOval(
                    brush = Brush.radialGradient(
                        colors = listOf(
                            Color(0x26000000),
                            Color.Transparent
                        ),
                        center = floorCenter,
                        radius = size.width * 0.55f
                    ),
                    topLeft = floorCenter.copy(x = floorCenter.x - size.width * 0.55f),
                    size = androidx.compose.ui.geometry.Size(size.width * 1.1f, size.height * 0.16f)
                )
            }

            Surface(
                modifier = Modifier
                    .size(300.dp, 390.dp)
                    .align(Alignment.Center)
                    .pointerInput(Unit) {
                        detectTransformGestures { _, pan, zoom, rotation ->
                            paperOffsetX += pan.x
                            paperOffsetY += pan.y
                            userScale = (userScale * zoom).coerceIn(0.62f, 1.8f)
                            userRotation += rotation * (180f / PI.toFloat())
                        }
                    }
                    .graphicsLayer(
                        translationX = paperOffsetX,
                        translationY = paperOffsetY,
                        scaleX = userScale,
                        scaleY = userScale,
                        rotationZ = userRotation
                    ),
                shape = RoundedCornerShape(2.dp),
                shadowElevation = 18.dp,
                color = Color.Transparent
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val paperRectInset = 18f
                        val paperRect = androidx.compose.ui.geometry.Rect(
                            paperRectInset,
                            paperRectInset,
                            size.width - paperRectInset,
                            size.height - paperRectInset
                        )

                        drawRoundRect(
                            color = Color(0x26000000),
                            topLeft = Offset(paperRect.left + 14f, paperRect.top + 16f),
                            size = androidx.compose.ui.geometry.Size(
                                paperRect.width,
                                paperRect.height
                            ),
                            cornerRadius = CornerRadius(3f, 3f),
                        )

                        val creaseX = paperRect.center.x
                        val foldedPull = paperRect.width * 0.38f * foldAmount
                        val foldLift = paperRect.width * 0.08f * foldAmount
                        val leftPanelRight = creaseX
                        val rightPanelRight = paperRect.right - foldedPull

                        drawRoundRect(
                            brush = Brush.linearGradient(
                                colors = listOf(
                                    Color(0xFFFFFEF7),
                                    Color(0xFFF1E8D6),
                                    Color(0xFFE7D9C0)
                                ),
                                start = Offset(paperRect.left, paperRect.top),
                                end = Offset(paperRect.right, paperRect.bottom)
                            ),
                            topLeft = Offset(paperRect.left, paperRect.top),
                            size = androidx.compose.ui.geometry.Size(leftPanelRight - paperRect.left, paperRect.height),
                            cornerRadius = CornerRadius(3f, 3f),
                        )

                        drawRoundRect(
                            brush = Brush.linearGradient(
                                colors = listOf(
                                    Color(0xFFF8FAF5),
                                    Color(0xFFE2EBE8),
                                    Color(0xFFCAD7D2)
                                ),
                                start = Offset(creaseX, paperRect.top),
                                end = Offset(rightPanelRight, paperRect.bottom)
                            ),
                            topLeft = Offset(creaseX - foldLift * 0.14f, paperRect.top + foldLift),
                            size = androidx.compose.ui.geometry.Size(
                                (rightPanelRight - creaseX + foldLift * 0.14f).coerceAtLeast(1f),
                                paperRect.height - foldLift * 1.2f
                            ),
                            cornerRadius = CornerRadius(3f, 3f),
                        )

                        drawRect(
                            brush = Brush.horizontalGradient(
                                colors = listOf(
                                    Color(0x33000000),
                                    Color.Transparent
                                ),
                                startX = creaseX - 12f,
                                endX = creaseX + 44f
                            ),
                            topLeft = Offset(creaseX - 8f, paperRect.top + 8f),
                            size = androidx.compose.ui.geometry.Size(
                                52f + foldAmount * 34f,
                                paperRect.height - 16f
                            )
                        )

                        repeat(26) { index ->
                            val y = paperRect.top + 18f + index * (paperRect.height - 36f) / 26f
                            val jitter = ((index * 17) % 11 - 5).toFloat()
                            drawLine(
                                color = Color(0xFF8E7D68).copy(alpha = 0.06f + (index % 3) * 0.012f),
                                start = Offset(paperRect.left + 10f + jitter, y),
                                end = Offset(rightPanelRight - 10f - jitter, y + foldLift * 0.04f),
                                strokeWidth = 0.7f
                            )
                        }

                        drawLine(
                            color = Color(0xFFB08D62).copy(alpha = 0.42f + foldAmount * 0.36f),
                            strokeWidth = 1.5f + foldAmount * 2.2f,
                            start = Offset(creaseX, paperRect.top + 10f),
                            end = Offset(creaseX, paperRect.bottom - 10f),
                            cap = androidx.compose.ui.graphics.StrokeCap.Round
                        )
                    }
                }
            }

            Canvas(modifier = Modifier.fillMaxSize()) {
                val dash = PathEffect.dashPathEffect(floatArrayOf(18f, 14f), 0f)
                drawLine(
                    color = Color(0xFF36A9FF).copy(alpha = 0.72f),
                    strokeWidth = 3.5f,
                    start = Offset(size.width * 0.5f, 18f),
                    end = Offset(size.width * 0.5f, size.height - 18f),
                    pathEffect = dash,
                    cap = androidx.compose.ui.graphics.StrokeCap.Round
                )
            }

            Surface(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 12.dp, start = 12.dp, end = 12.dp),
                shape = RoundedCornerShape(18.dp),
                color = Color(0xDDF7EBD8)
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(
                        text = warningText,
                        color = Color(0xFF47382D),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                    if (!isSensorActive || !isPostureReady) {
                        Text(
                            text = if (!isSensorActive) state.sensorStatus else postureHint,
                            color = warningColor,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Medium
                        )
                    }
                }
            }

            Text(
                text = "one finger: move   two fingers: scale / rotate",
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 14.dp),
                color = Color(0xB8FFF4E8),
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }

    @Composable
    private fun ProbeMetric(
        title: String,
        value: String,
        valueColor: Color,
        modifier: Modifier = Modifier
    ) {
        Column(modifier = modifier) {
            Text(
                text = title,
                color = Color(0xFFD0C8BD),
                fontSize = 10.sp,
                fontWeight = FontWeight.SemiBold
            )
            Text(
                text = value,
                color = valueColor,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }

    private fun formatAngle(angle: Float?): String {
        return angle?.let { "%.1f°".format(it) } ?: "—"
    }
}

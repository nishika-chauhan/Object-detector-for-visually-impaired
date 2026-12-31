package com.assistive.yolodetector.ui

import android.view.ViewGroup
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.assistive.yolodetector.model.DetectorUiState

private val BgBlack = Color(0xFF000000)
private val SafetyYellow = Color(0xFFFFD600)
private val HazardRed = Color(0xFFFF3D00)
private val SurfaceDark = Color(0xFF1A1A1A)
private val TextWhite = Color(0xFFFFFFFF)
private val TextMuted = Color(0xFFBDBDBD)

/**
 * Minimal hands-free, high-contrast accessible screen designed for visually impaired users:
 *  - Voice-first black/yellow high-contrast layout (OLED power saving)
 *  - Huge primary tap target (Start / Pause guidance)
 *  - Explicit TalkBack semantics (Role, stateDescription, contentDescription)
 *  - Optional dimmed camera preview toggle for sighted helpers or demos
 *  - One-tap `.onnx` model import from Google Drive / phone storage
 */
@Composable
fun AssistiveScreen(
    state: DetectorUiState,
    previewViewProvider: (PreviewView) -> Unit,
    onToggleRunning: () -> Unit,
    onRequestPermission: () -> Unit,
    onImportModel: () -> Unit,
    onTogglePreview: () -> Unit
) {
    val borderColor = when {
        state.lastIsHazard && state.isRunning -> HazardRed
        state.isRunning -> SafetyYellow
        else -> Color(0xFF424242)
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(BgBlack)
    ) {
        // Camera preview stays hidden in voice-only mode (0f alpha / off) for battery & focus.
        if (state.showPreview && state.hasCameraPermission) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    PreviewView(ctx).apply {
                        layoutParams = ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.MATCH_PARENT
                        )
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }.also(previewViewProvider)
                }
            )
            // Dark scrim keeps yellow/white controls high-contrast over live video
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xAA000000))
            )
        } else {
            // Ensure PreviewView can bind even in voice-only mode
            AndroidView(
                modifier = Modifier
                    .height(1.dp)
                    .fillMaxWidth(),
                factory = { ctx -> PreviewView(ctx).also(previewViewProvider) }
            )
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp, vertical = 24.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            // Top status bar: app title + FPS + model status
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    text = "VisionGuide",
                    color = SafetyYellow,
                    fontSize = 24.sp,
                    fontWeight = FontWeight.ExtraBold,
                    modifier = Modifier.semantics { heading() }
                )
                Spacer(modifier = Modifier.height(6.dp))
                val fpsLabel = if (state.isRunning && state.fps > 0f) {
                    "  •  ${"%.1f".format(state.fps)} FPS"
                } else {
                    ""
                }
                Text(
                    text = "${state.modelLabel}$fpsLabel",
                    color = TextMuted,
                    fontSize = 14.sp,
                    textAlign = TextAlign.Center
                )
            }

            // Huge primary hands-free tap area (Start / Pause or Grant Camera Permission)
            val primaryLabel = when {
                !state.hasCameraPermission -> "ENABLE CAMERA"
                !state.modelLoaded -> "LOAD MODEL (.ONNX)"
                state.isRunning -> "PAUSE"
                else -> "START"
            }
            val primarySubtext = when {
                !state.hasCameraPermission -> "Tap anywhere here to allow rear camera access"
                !state.modelLoaded -> "Tap to pick best.onnx downloaded from Google Drive"
                state.isRunning -> state.lastAnnouncement
                else -> "Tap anywhere here to resume voice guidance"
            }
            val primaryStateDesc = when {
                !state.hasCameraPermission -> "Camera permission required"
                !state.modelLoaded -> "No YOLO model loaded"
                state.isRunning -> "Guidance active"
                else -> "Guidance paused"
            }
            val onPrimaryClick = when {
                !state.hasCameraPermission -> onRequestPermission
                !state.modelLoaded -> onImportModel
                else -> onToggleRunning
            }

            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .padding(vertical = 20.dp)
                    .semantics(mergeDescendants = true) {
                        stateDescription = primaryStateDesc
                        contentDescription = "$primaryLabel. $primarySubtext"
                    }
                    .clickable(role = Role.Button, onClick = onPrimaryClick),
                shape = RoundedCornerShape(28.dp),
                color = if (state.isRunning) Color(0xFF141200) else SurfaceDark,
                border = BorderStroke(if (state.isRunning) 6.dp else 3.dp, borderColor)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(24.dp),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(
                        text = primaryLabel,
                        color = if (state.lastIsHazard && state.isRunning) HazardRed else SafetyYellow,
                        fontSize = 42.sp,
                        fontWeight = FontWeight.Black,
                        textAlign = TextAlign.Center,
                        lineHeight = 46.sp
                    )
                    Spacer(modifier = Modifier.height(20.dp))
                    Text(
                        text = primarySubtext,
                        color = TextWhite,
                        fontSize = 22.sp,
                        fontWeight = FontWeight.SemiBold,
                        textAlign = TextAlign.Center,
                        lineHeight = 30.sp
                    )
                    if (state.isRunning && state.lastZone != null) {
                        Spacer(modifier = Modifier.height(16.dp))
                        Text(
                            text = state.lastZone.shortLabel,
                            color = SafetyYellow,
                            fontSize = 20.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }

            // Minimal high-contrast bottom action row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                OutlinedButton(
                    onClick = onImportModel,
                    modifier = Modifier
                        .weight(1f)
                        .height(60.dp)
                        .semantics {
                            contentDescription = "Import ONNX model file from phone storage or Google Drive"
                        },
                    shape = RoundedCornerShape(16.dp),
                    border = BorderStroke(2.dp, SafetyYellow),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = SafetyYellow)
                ) {
                    Text("MODEL", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }

                Button(
                    onClick = onTogglePreview,
                    modifier = Modifier
                        .weight(1f)
                        .height(60.dp)
                        .semantics {
                            stateDescription = if (state.showPreview) "Preview visible" else "Voice only mode"
                            contentDescription = if (state.showPreview) {
                                "Hide camera preview and switch to voice only black screen"
                            } else {
                                "Show camera preview behind controls"
                            }
                        },
                    shape = RoundedCornerShape(16.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (state.showPreview) SafetyYellow else SurfaceDark,
                        contentColor = if (state.showPreview) BgBlack else TextWhite
                    )
                ) {
                    Text(
                        text = if (state.showPreview) "HIDE CAM" else "SHOW CAM",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }
    }
}

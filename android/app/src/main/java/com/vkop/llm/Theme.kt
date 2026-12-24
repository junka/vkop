package com.vkop.llm

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

/** Palette mirrored from llm/server/web_ui.html. */
data class VkopColors(
    val surface0: Color,
    val surface1: Color,
    val surface2: Color,
    val border: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textMuted: Color,
    val primary: Color,
    val good: Color,
    val warning: Color,
    val critical: Color,
    val userBubble: Color,
    val assistantBubble: Color,
    val thinkBg: Color,
    val codeBg: Color,
)

val LightVkop = VkopColors(
    surface0 = Color(0xFFF6F7F9),
    surface1 = Color(0xFFFFFFFF),
    surface2 = Color(0xFFF0F2F5),
    border = Color(0xFFE2E5EA),
    textPrimary = Color(0xFF191919),
    textSecondary = Color(0xFF666666),
    textMuted = Color(0xFF8B8F96),
    primary = Color(0xFF257DE0),
    good = Color(0xFF0AAC23),
    warning = Color(0xFFFBB315),
    critical = Color(0xFFDC3C3D),
    userBubble = Color(0xFFEAF2FD),
    assistantBubble = Color(0xFFFFFFFF),
    thinkBg = Color(0xFFF3F4F7),
    codeBg = Color(0xFFF0F2F5),
)

val DarkVkop = VkopColors(
    surface0 = Color(0xFF111214),
    surface1 = Color(0xFF191919),
    surface2 = Color(0xFF222426),
    border = Color(0xFF2C2F33),
    textPrimary = Color(0xFFEFEFEF),
    textSecondary = Color(0xFF9C9C9C),
    textMuted = Color(0xFF7A7E85),
    primary = Color(0xFF338CED),
    good = Color(0xFF00A888),
    warning = Color(0xFFFBB315),
    critical = Color(0xFFDC3C3D),
    userBubble = Color(0xFF1C2F4A),
    assistantBubble = Color(0xFF1D1E20),
    thinkBg = Color(0xFF232528),
    codeBg = Color(0xFF24272A),
)

object VkopTheme {
    @Composable
    fun colors(): VkopColors {
        val dark = isSystemInDarkTheme()
        return if (dark) DarkVkop else LightVkop
    }
}

@Composable
fun VkopMaterialTheme(dark: Boolean, content: @Composable () -> Unit) {
    val c = if (dark) DarkVkop else LightVkop
    val scheme = if (dark) {
        darkColorScheme(
            primary = c.primary,
            background = c.surface0,
            surface = c.surface1,
            onBackground = c.textPrimary,
            onSurface = c.textPrimary,
            surfaceVariant = c.surface2,
            onSurfaceVariant = c.textSecondary,
            outline = c.border,
            error = c.critical,
        )
    } else {
        lightColorScheme(
            primary = c.primary,
            background = c.surface0,
            surface = c.surface1,
            onBackground = c.textPrimary,
            onSurface = c.textPrimary,
            surfaceVariant = c.surface2,
            onSurfaceVariant = c.textSecondary,
            outline = c.border,
            error = c.critical,
        )
    }
    MaterialTheme(colorScheme = scheme, content = content)
}

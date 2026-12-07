using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.Controls;

namespace HumanCrossing.Input
{
    public sealed class JoystickLocomotionInput : ILocomotionInput
    {
        public const int RunButtonNumber = 5;
        public const int RecordButtonNumber = 6;
        public const int ResetButtonNumber = 8;

        private const float StickDeadzone = 0.12f;
        private readonly float walkCommandScale;

        public JoystickLocomotionInput(float newWalkCommandScale = 0.5f)
        {
            walkCommandScale = Mathf.Clamp01(newWalkCommandScale);
        }

        public Vector2 VelocityCommand
        {
            get
            {
                Joystick joystick = Joystick.current;
                if (joystick == null || joystick.stick == null)
                {
                    return Vector2.zero;
                }

                return ResolveVelocityCommand(
                    ReadDirectionalStick(joystick),
                    JoystickButtonUtility.IsPressed(
                        joystick,
                        RunButtonNumber),
                    walkCommandScale);
            }
        }

        public static Vector2 ResolveDirectionalStick(
            bool leftPressed,
            bool rightPressed,
            bool upPressed,
            bool downPressed,
            Vector2 axisFallback)
        {
            float horizontal =
                (rightPressed ? 1f : 0f) - (leftPressed ? 1f : 0f);
            float vertical =
                (upPressed ? 1f : 0f) - (downPressed ? 1f : 0f);
            Vector2 digital = new Vector2(horizontal, vertical);
            return digital.sqrMagnitude > 0f
                ? Vector2.ClampMagnitude(digital, 1f)
                : Vector2.ClampMagnitude(axisFallback, 1f);
        }

        public static Vector2 ResolveVelocityCommand(
            Vector2 rawStick,
            bool runHeld,
            float walkScale)
        {
            Vector2 stick = Vector2.ClampMagnitude(rawStick, 1f);
            if (stick.magnitude < StickDeadzone)
            {
                return Vector2.zero;
            }

            // This controller is mounted sideways for the crossing task:
            // stick right/left maps to forward/backward across the road,
            // while stick up/down maps to left/right along the road.
            Vector2 direction = Vector2.ClampMagnitude(
                new Vector2(stick.x, stick.y),
                1f);
            bool movingBackward = direction.x < -0.001f;
            float scale = movingBackward || runHeld
                ? 1f
                : Mathf.Clamp01(walkScale);
            return direction * scale;
        }

        private static Vector2 ReadDirectionalStick(Joystick joystick)
        {
            return ResolveDirectionalStick(
                joystick.stick.left.isPressed,
                joystick.stick.right.isPressed,
                joystick.stick.up.isPressed,
                joystick.stick.down.isPressed,
                joystick.stick.ReadValue());
        }
    }

    public static class JoystickButtonUtility
    {
        public static bool IsPressed(int buttonNumber)
        {
            return IsPressed(Joystick.current, buttonNumber);
        }

        public static bool WasPressedThisFrame(int buttonNumber)
        {
            ButtonControl button = FindButton(Joystick.current, buttonNumber);
            return button != null && button.wasPressedThisFrame;
        }

        public static bool IsPressed(
            Joystick joystick,
            int buttonNumber)
        {
            ButtonControl button = FindButton(joystick, buttonNumber);
            return button != null && button.isPressed;
        }

        private static ButtonControl FindButton(
            Joystick joystick,
            int buttonNumber)
        {
            if (joystick == null || buttonNumber < 1)
            {
                return null;
            }

            return joystick.TryGetChildControl<ButtonControl>(
                "button" + buttonNumber);
        }
    }
}

using UnityEngine;
using UnityEngine.InputSystem;

namespace HumanCrossing.Input
{
    public sealed class KeyboardLocomotionInput : ILocomotionInput
    {
        private readonly float walkCommandScale;

        public KeyboardLocomotionInput(float newWalkCommandScale = 0.5f)
        {
            walkCommandScale = Mathf.Clamp01(newWalkCommandScale);
        }

        public Vector2 VelocityCommand
        {
            get
            {
                Keyboard keyboard = Keyboard.current;
                if (keyboard == null)
                {
                    return Vector2.zero;
                }

                float crossing = 0f;
                float alongRoad = 0f;

                if (keyboard.wKey.isPressed) crossing += 1f;
                if (keyboard.sKey.isPressed) crossing -= 1f;
                if (keyboard.aKey.isPressed) alongRoad -= 1f;
                if (keyboard.dKey.isPressed) alongRoad += 1f;

                Vector2 direction = Vector2.ClampMagnitude(
                    new Vector2(crossing, alongRoad),
                    1f);
                bool backward = crossing < -0.001f;
                bool runHeld =
                    keyboard.leftShiftKey.isPressed ||
                    keyboard.rightShiftKey.isPressed;
                float scale = backward || runHeld ? 1f : walkCommandScale;
                return direction * scale;
            }
        }
    }
}

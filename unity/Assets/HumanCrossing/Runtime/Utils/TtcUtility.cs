using UnityEngine;

namespace HumanCrossing.Utils
{
    public static class TtcUtility
    {
        public static float Calculate(
            Vector3 relativePosition,
            Vector3 relativeVelocity)
        {
            float closingSpeed = -Vector3.Dot(
                relativePosition.normalized,
                relativeVelocity);

            if (relativePosition.sqrMagnitude < 0.0001f)
            {
                return 0f;
            }

            if (closingSpeed <= 0.0001f)
            {
                return float.PositiveInfinity;
            }

            return relativePosition.magnitude / closingSpeed;
        }
    }
}

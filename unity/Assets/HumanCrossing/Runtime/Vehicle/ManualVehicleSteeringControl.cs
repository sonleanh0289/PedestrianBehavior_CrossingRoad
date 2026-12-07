using UnityEngine;

namespace HumanCrossing.Vehicle
{
    /// <summary>Simple bicycle steering; right is positive relative to the car's travel direction.</summary>
    public static class ManualVehicleSteeringControl
    {
        public const float MaximumAngleDegrees = 30f;
        public const float AngleRateDegreesPerSecond = 90f;
        public const float MaximumLateralAcceleration = 4f;

        public static float Axis(float value) => Finite(value) ? Mathf.Clamp(value,-1f,1f) : 0f;
        public static float Wheelbase(float length) => Finite(length) ? Mathf.Max(1f,length*.6f) : 2.7f;

        public static float NextAngle(float current, float input, float speed, float wheelbase, float seconds)
        {
            speed = Finite(speed) ? Mathf.Max(0f,speed) : 0f;
            wheelbase = Finite(wheelbase) ? Mathf.Max(1f,wheelbase) : 2.7f;
            seconds = Finite(seconds) ? Mathf.Max(0f,seconds) : 0f;
            current = Finite(current) ? current : 0f;
            float limit = Mathf.Min(MaximumAngleDegrees,
                Mathf.Atan(MaximumLateralAcceleration*wheelbase/Mathf.Max(.01f,speed*speed))*Mathf.Rad2Deg);
            float angle = Mathf.MoveTowards(current,Axis(input)*limit,AngleRateDegreesPerSecond*seconds);
            return Mathf.Clamp(angle,-limit,limit);
        }

        public static float YawDegrees(float speed, float wheelbase, float angle, float seconds)
        {
            if (!Finite(speed) || !Finite(wheelbase) || !Finite(angle) || !Finite(seconds) || speed<=0f || seconds<=0f)
                return 0f;
            return speed/Mathf.Max(1f,wheelbase)*Mathf.Tan(Mathf.Clamp(angle,-MaximumAngleDegrees,MaximumAngleDegrees)*Mathf.Deg2Rad)*seconds*Mathf.Rad2Deg;
        }

        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }
}

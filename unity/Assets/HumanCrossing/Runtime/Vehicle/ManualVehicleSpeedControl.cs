using UnityEngine;

namespace HumanCrossing.Vehicle
{
    /// <summary>Longitudinal driver input. Brake wins over throttle; neutral coasts.</summary>
    public static class ManualVehicleSpeedControl
    {
        public static float NextSpeed(float speed, float throttle, float brake, bool emergency,
            float maximumSpeed, VehicleDynamics dynamics, float seconds)
        {
            throttle = Axis(throttle); brake = Axis(brake);
            seconds = Finite(seconds) ? Mathf.Max(0f, seconds) : 0f;
            maximumSpeed = Finite(maximumSpeed) ? Mathf.Max(0f, maximumSpeed) : 0f;
            speed = Finite(speed) ? Mathf.Max(0f, speed) : 0f;
            float change = emergency ? -dynamics.emergencyDecelerationMps2
                : brake > 0f ? -dynamics.comfortableDecelerationMps2 * brake
                : dynamics.accelerationMps2 * throttle;
            return Mathf.Clamp(speed + change * seconds, 0f, maximumSpeed);
        }

        public static float Axis(float value) => Finite(value) ? Mathf.Clamp01(value) : 0f;
        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }
}

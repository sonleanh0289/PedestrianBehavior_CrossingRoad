using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Conservative expert used only by the command-line demo collector.
    /// It waits for the complete vehicle body to clear the crosswalk, then
    /// commits to crossing so a newly spawned vehicle cannot make it stop in
    /// the active lane.
    /// </summary>
    public static class ScriptedExpertPolicy
    {
        public const float DefaultClearanceMeters = 1.5f;

        public static Vector2 ResolveVelocityAction(
            bool crossingCommitted,
            VehicleController activeVehicle,
            float clearanceMeters = DefaultClearanceMeters)
        {
            if (crossingCommitted ||
                IsVehicleClear(activeVehicle, clearanceMeters))
            {
                return Vector2.right;
            }

            return Vector2.zero;
        }

        public static bool IsVehicleClear(
            VehicleController activeVehicle,
            float clearanceMeters = DefaultClearanceMeters)
        {
            if (activeVehicle == null)
            {
                return true;
            }

            float halfLength = Mathf.Max(
                0f,
                activeVehicle.Dimensions.length * 0.5f);
            float requiredCenterZ =
                -(halfLength + Mathf.Max(0f, clearanceMeters));
            return activeVehicle.transform.position.z <= requiredCenterZ;
        }
    }
}

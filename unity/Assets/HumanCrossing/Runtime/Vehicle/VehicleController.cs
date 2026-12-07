using System;
using HumanCrossing.Player;
using HumanCrossing.Utils;
using UnityEngine;

namespace HumanCrossing.Vehicle
{
    [RequireComponent(typeof(Rigidbody))]
    public sealed class VehicleController : MonoBehaviour
    {
        private const float StoppedSpeedThreshold = 0.05f;

        private Rigidbody vehicleBody;
        private PlayerController pedestrian;
        private VehicleResponseSettings responseSettings;
        private VehicleDynamics dynamics;
        private float clearanceElapsed;
        private float activeDecelerationMps2;
        private bool operational;
        private BranchMergeRoute route;
        private float routeDistance;
        private float trafficSpeedLimit = float.PositiveInfinity;
        private float trafficTravelLimit = float.PositiveInfinity;
        private float manualThrottle, manualBrake, manualMaximumSpeed;
        private bool manualEmergencyBrake;
        private bool manualSteeringEnabled;
        private float manualSteeringInput, manualSteeringAngle;
        public bool ManualControlActive { get; private set; }
        public bool ManualSteeringActive => ManualControlActive && manualSteeringEnabled;

        [SerializeField] private VehicleArchetype archetype;
        [SerializeField] private VehicleDimensions dimensions;
        [SerializeField, Min(0f)] private float groundOffset = 0.725f;

        public float SpeedMps { get; private set; }
        public float InitialSpeedMps { get; private set; }
        public float TargetSpeedMps { get; private set; }
        public float CurrentAccelerationMps2 { get; private set; }
        public Vector3 Velocity { get { return (ManualSteeringActive && vehicleBody != null ? vehicleBody.rotation : transform.rotation) * Vector3.back * SpeedMps; } }
        public BranchMergeRoute Route => route;
        public float RouteDistance => routeDistance;
        public float SteeringAngle => ManualSteeringActive ? manualSteeringAngle : route != null ? route.SteeringAngle(routeDistance, dimensions.length * .6f) : 0f;
        public VehicleArchetype Archetype { get { return archetype; } }
        public VehicleDimensions Dimensions { get { return dimensions; } }
        public float GroundOffset { get { return groundOffset; } }
        public VehicleResponseProfile ResponseProfile { get; private set; }
        public VehicleMotionState MotionState { get; private set; }
        public bool ConflictPredicted { get; private set; }
        public bool IsBraking { get { return CurrentAccelerationMps2 < -0.001f; } }
        public VehicleConflictAssessment ConflictAssessment { get; private set; }
        public VehicleDynamics Dynamics { get { return dynamics; } }

        public event Action<VehicleController, VehicleMotionState>
            MotionStateChanged;

        private void Awake()
        {
            vehicleBody = GetComponent<Rigidbody>();
            vehicleBody.isKinematic = true;
            vehicleBody.useGravity = false;
            vehicleBody.interpolation = RigidbodyInterpolation.Interpolate;
            vehicleBody.collisionDetectionMode =
                CollisionDetectionMode.ContinuousSpeculative;
        }

        private void FixedUpdate()
        {
            if (!operational)
            {
                return;
            }

            float deltaTime = Time.fixedDeltaTime;
            if (ManualControlActive)
            {
                UpdateConflictAssessment(); // observation/logging only; never automatic pedestrian braking
                float previous = SpeedMps;
                SpeedMps = ManualVehicleSpeedControl.NextSpeed(SpeedMps, manualThrottle, manualBrake,
                    manualEmergencyBrake, manualMaximumSpeed, dynamics, deltaTime);
                TargetSpeedMps = manualEmergencyBrake || manualBrake > 0f ? 0f
                    : manualThrottle > 0f ? manualMaximumSpeed : SpeedMps;
                CurrentAccelerationMps2 = deltaTime > 0f ? (SpeedMps - previous) / deltaTime : 0f;
                SetMotionState(SpeedMps <= StoppedSpeedThreshold ? VehicleMotionState.Stopped
                    : manualEmergencyBrake ? VehicleMotionState.EmergencyBraking
                    : manualBrake > 0f ? VehicleMotionState.SlowingDown : VehicleMotionState.Cruising);
            }
            else
            {
                UpdateResponse(deltaTime);
                if (route != null)
                    TargetSpeedMps = Mathf.Min(TargetSpeedMps, route.SpeedLimit(routeDistance,
                        InitialSpeedMps, dynamics.comfortableDecelerationMps2));
                if (trafficSpeedLimit < TargetSpeedMps)
                {
                    TargetSpeedMps = trafficSpeedLimit;
                    activeDecelerationMps2 = Mathf.Max(activeDecelerationMps2, dynamics.emergencyDecelerationMps2);
                }
                ApplySpeed(deltaTime);
            }
            if (SpeedMps * deltaTime > trafficTravelLimit)
            {
                float previous = SpeedMps;
                SpeedMps = trafficTravelLimit / deltaTime;
                CurrentAccelerationMps2 += (SpeedMps - previous) / deltaTime;
            }
            if (ManualSteeringActive)
            {
                float wheelbase = ManualVehicleSteeringControl.Wheelbase(dimensions.length);
                manualSteeringAngle = ManualVehicleSteeringControl.NextAngle(manualSteeringAngle,
                    manualSteeringInput,SpeedMps,wheelbase,deltaTime);
                float yaw = ManualVehicleSteeringControl.YawDegrees(SpeedMps,wheelbase,manualSteeringAngle,deltaTime);
                Quaternion rotation = vehicleBody.rotation;
                // Midpoint heading follows a curve instead of sliding sideways.
                Vector3 travel = (rotation*Quaternion.AngleAxis(yaw*.5f,Vector3.up))*Vector3.back*SpeedMps*deltaTime;
                vehicleBody.MovePosition(vehicleBody.position+travel);
                vehicleBody.MoveRotation(rotation*Quaternion.AngleAxis(yaw,Vector3.up));
            }
            else if (route == null)
                vehicleBody.MovePosition(vehicleBody.position + (Velocity * deltaTime));
            else
            {
                routeDistance += SpeedMps * deltaTime;
                route.Evaluate(routeDistance, out Vector3 position, out Vector3 direction);
                vehicleBody.MovePosition(position);
                vehicleBody.MoveRotation(Quaternion.LookRotation(-direction, Vector3.up));
            }
        }

        public void Initialize(Vector3 spawnPosition, float speedMps)
        {
            Initialize(
                spawnPosition,
                speedMps,
                null,
                VehicleResponseProfile.NonReactive,
                VehicleResponseSettings.Default);
        }

        public void Initialize(
            Vector3 spawnPosition,
            float speedMps,
            PlayerController newPedestrian,
            VehicleResponseProfile responseProfile,
            VehicleResponseSettings settings)
        {
            if (vehicleBody == null)
            {
                vehicleBody = GetComponent<Rigidbody>();
            }

            settings.ValidateOrThrow();
            pedestrian = newPedestrian;
            responseSettings = settings;
            dynamics = VehicleResponseCatalog.GetDynamics(archetype);
            ResponseProfile = responseProfile;
            InitialSpeedMps = Mathf.Max(0f, speedMps);
            SpeedMps = InitialSpeedMps;
            TargetSpeedMps = InitialSpeedMps;
            CurrentAccelerationMps2 = 0f;
            activeDecelerationMps2 = dynamics.comfortableDecelerationMps2;
            clearanceElapsed = settings.clearanceDelaySeconds;
            ConflictPredicted = false;
            MotionState = VehicleMotionState.Cruising;
            operational = true;
            route = null;
            routeDistance = 0f;
            trafficSpeedLimit = trafficTravelLimit = float.PositiveInfinity;
            ManualControlActive = false;
            manualThrottle = manualBrake = 0f;
            manualEmergencyBrake = false;
            manualSteeringEnabled = false;
            manualSteeringInput = manualSteeringAngle = 0f;

            vehicleBody.position = spawnPosition;
            vehicleBody.rotation = Quaternion.identity;
            transform.position = spawnPosition;
            transform.rotation = Quaternion.identity;
            gameObject.SetActive(true);
        }

        public void SetRoute(BranchMergeRoute newRoute)
        {
            route = newRoute; routeDistance = 0f;
            if (route == null) return;
            route.Evaluate(0f, out Vector3 position, out Vector3 direction);
            Quaternion rotation = Quaternion.LookRotation(-direction, Vector3.up);
            vehicleBody.position = position; vehicleBody.rotation = rotation;
            transform.SetPositionAndRotation(position, rotation);
        }

        public void SetTrafficConstraint(float speedLimit, float maximumTravel)
        {
            trafficSpeedLimit = Mathf.Max(0f, speedLimit);
            trafficTravelLimit = Mathf.Max(0f, maximumTravel);
        }

        public void SetManualControl(bool active, float maximumSpeedMps = 22.22f, bool allowSteering = false)
        {
            if (active && route != null)
                throw new InvalidOperationException("Manual speed control requires a straight vehicle route.");
            if (float.IsNaN(maximumSpeedMps) || float.IsInfinity(maximumSpeedMps) || maximumSpeedMps <= 0f)
                throw new ArgumentOutOfRangeException(nameof(maximumSpeedMps));
            ManualControlActive = active;
            manualMaximumSpeed = maximumSpeedMps;
            manualThrottle = manualBrake = 0f; manualEmergencyBrake = false;
            manualSteeringEnabled = active && allowSteering;
            manualSteeringInput = manualSteeringAngle = 0f;
            if (active) trafficSpeedLimit = trafficTravelLimit = float.PositiveInfinity;
        }

        public void SetManualInput(float throttle, float brake, bool emergencyBrake, float steering = 0f)
        {
            manualThrottle = ManualVehicleSpeedControl.Axis(throttle);
            manualBrake = ManualVehicleSpeedControl.Axis(brake);
            manualEmergencyBrake = emergencyBrake;
            manualSteeringInput = ManualVehicleSteeringControl.Axis(steering);
        }

        public float CalculateTtc(Vector3 pedestrianPosition, Vector3 pedestrianVelocity)
        {
            if (route == null)
                return TtcUtility.Calculate(transform.position - pedestrianPosition, Velocity - pedestrianVelocity);
            var settings = responseSettings; settings.lookaheadSeconds = 10f;
            return BranchRouteConflictPredictor.Assess(route, routeDistance, SpeedMps, InitialSpeedMps,
                dynamics.comfortableDecelerationMps2, dimensions, pedestrianPosition, pedestrianVelocity,
                settings).vehicleEntrySeconds;
        }

        public void Stop()
        {
            operational = false;
            SpeedMps = 0f;
            TargetSpeedMps = 0f;
            CurrentAccelerationMps2 = 0f;
            ConflictPredicted = false;
            MotionState = VehicleMotionState.Stopped;
        }

        public void ApplyRemoteState(Vector3 position, Quaternion rotation,
            float speed, float targetSpeed, float acceleration,
            VehicleMotionState motion, bool conflict)
        {
            operational = false;
            route = null;
            vehicleBody.interpolation = RigidbodyInterpolation.None;
            vehicleBody.position = position;
            vehicleBody.rotation = rotation;
            transform.SetPositionAndRotation(position, rotation);
            SpeedMps = speed;
            TargetSpeedMps = targetSpeed;
            CurrentAccelerationMps2 = acceleration;
            MotionState = motion;
            ConflictPredicted = conflict;
        }

        public void ConfigureArchetype(
            VehicleArchetype newArchetype,
            VehicleDimensions newDimensions)
        {
            archetype = newArchetype;
            dimensions = newDimensions;
            groundOffset = newDimensions.height * 0.5f;
            dynamics = VehicleResponseCatalog.GetDynamics(archetype);
        }

        private void UpdateConflictAssessment()
        {
            if (pedestrian != null)
            {
                if (ManualSteeringActive)
                {
                    // The straight predictor uses local -Z as forward. Rotate
                    // pedestrian position/velocity into the steered car frame.
                    Quaternion inverse = Quaternion.Inverse(vehicleBody.rotation);
                    ConflictAssessment = VehicleConflictPredictor.Assess(Vector3.zero,SpeedMps,dimensions,
                        inverse*(pedestrian.transform.position-vehicleBody.position),
                        inverse*pedestrian.CurrentVelocity,responseSettings);
                    ConflictPredicted = ConflictAssessment.conflictPredicted;
                    return;
                }
                ConflictAssessment = route != null
                    // Keep a blocked route occupied even while stopped; otherwise
                    // zero-speed prediction repeatedly resumes into the pedestrian.
                    ? BranchRouteConflictPredictor.Assess(route, routeDistance,
                        Mathf.Max(SpeedMps, Mathf.Min(InitialSpeedMps, route.TurnSpeed)), InitialSpeedMps,
                        dynamics.comfortableDecelerationMps2, dimensions, pedestrian.transform.position,
                        pedestrian.CurrentVelocity, responseSettings, SpeedMps)
                    : VehicleConflictPredictor.Assess(
                    vehicleBody.position,
                    SpeedMps,
                    dimensions,
                    pedestrian.transform.position,
                    pedestrian.CurrentVelocity,
                    responseSettings);
                ConflictPredicted = ConflictAssessment.conflictPredicted;
            }
            else
            {
                ConflictAssessment = default(VehicleConflictAssessment);
                ConflictPredicted = false;
            }

        }

        private void UpdateResponse(float deltaTime)
        {
            UpdateConflictAssessment();
            switch (ResponseProfile)
            {
                case VehicleResponseProfile.SlowDown:
                    UpdateSlowDownResponse(deltaTime);
                    break;
                case VehicleResponseProfile.YieldStop:
                    UpdateYieldResponse(deltaTime);
                    break;
                case VehicleResponseProfile.EmergencyBrake:
                    UpdateEmergencyResponse(deltaTime);
                    break;
                default:
                    TargetSpeedMps = InitialSpeedMps;
                    activeDecelerationMps2 =
                        dynamics.comfortableDecelerationMps2;
                    SetMotionState(trafficSpeedLimit <= StoppedSpeedThreshold && SpeedMps <= StoppedSpeedThreshold
                        ? VehicleMotionState.Stopped : VehicleMotionState.Cruising);
                    break;
            }
        }

        private void UpdateSlowDownResponse(float deltaTime)
        {
            float slowSpeed = Mathf.Min(
                InitialSpeedMps,
                Mathf.Max(
                    responseSettings.minimumSlowSpeedMps,
                    InitialSpeedMps * responseSettings.slowDownFactor));
            if (ConflictPredicted)
            {
                clearanceElapsed = 0f;
                TargetSpeedMps = slowSpeed;
                activeDecelerationMps2 =
                    dynamics.comfortableDecelerationMps2;
                SetMotionState(VehicleMotionState.SlowingDown);
                return;
            }

            ResumeAfterClearance(deltaTime, slowSpeed);
        }

        private void UpdateYieldResponse(float deltaTime)
        {
            if (ConflictPredicted)
            {
                clearanceElapsed = 0f;
                TargetSpeedMps = 0f;
                float required = ConflictAssessment.requiredDecelerationMps2;
                activeDecelerationMps2 = float.IsInfinity(required)
                    ? dynamics.emergencyDecelerationMps2
                    : Mathf.Clamp(
                        required,
                        dynamics.comfortableDecelerationMps2,
                        dynamics.emergencyDecelerationMps2);
                SetMotionState(
                    SpeedMps <= StoppedSpeedThreshold
                        ? VehicleMotionState.Stopped
                        : VehicleMotionState.YieldBraking);
                return;
            }

            ResumeAfterClearance(deltaTime, 0f);
        }

        private void UpdateEmergencyResponse(float deltaTime)
        {
            bool emergencyActive = ConflictPredicted &&
                (ConflictAssessment.vehicleEntrySeconds <=
                    responseSettings.emergencyTriggerSeconds ||
                 MotionState == VehicleMotionState.EmergencyBraking ||
                 MotionState == VehicleMotionState.Stopped);
            if (emergencyActive)
            {
                clearanceElapsed = 0f;
                TargetSpeedMps = 0f;
                activeDecelerationMps2 =
                    dynamics.emergencyDecelerationMps2;
                SetMotionState(
                    SpeedMps <= StoppedSpeedThreshold
                        ? VehicleMotionState.Stopped
                        : VehicleMotionState.EmergencyBraking);
                return;
            }

            ResumeAfterClearance(deltaTime, InitialSpeedMps);
        }

        private void ResumeAfterClearance(float deltaTime, float holdSpeed)
        {
            if (MotionState == VehicleMotionState.Cruising ||
                MotionState == VehicleMotionState.Resuming)
            {
                TargetSpeedMps = InitialSpeedMps;
                SetMotionState(
                    SpeedMps + 0.001f < InitialSpeedMps
                        ? VehicleMotionState.Resuming
                        : VehicleMotionState.Cruising);
                return;
            }

            clearanceElapsed += deltaTime;
            if (clearanceElapsed < responseSettings.clearanceDelaySeconds)
            {
                TargetSpeedMps = holdSpeed;
                return;
            }

            TargetSpeedMps = InitialSpeedMps;
            SetMotionState(
                SpeedMps + 0.001f < InitialSpeedMps
                    ? VehicleMotionState.Resuming
                    : VehicleMotionState.Cruising);
        }

        private void ApplySpeed(float deltaTime)
        {
            float previousSpeed = SpeedMps;
            if (SpeedMps > TargetSpeedMps)
            {
                SpeedMps = Mathf.MoveTowards(
                    SpeedMps,
                    TargetSpeedMps,
                    activeDecelerationMps2 * deltaTime);
            }
            else if (SpeedMps < TargetSpeedMps)
            {
                SpeedMps = Mathf.MoveTowards(
                    SpeedMps,
                    TargetSpeedMps,
                    dynamics.accelerationMps2 * deltaTime);
            }

            CurrentAccelerationMps2 = deltaTime > 0f
                ? (SpeedMps - previousSpeed) / deltaTime
                : 0f;
            if (TargetSpeedMps <= 0f && SpeedMps <= StoppedSpeedThreshold)
            {
                SpeedMps = 0f;
                SetMotionState(VehicleMotionState.Stopped);
            }
            else if (MotionState == VehicleMotionState.Resuming &&
                     Mathf.Approximately(SpeedMps, InitialSpeedMps))
            {
                SetMotionState(VehicleMotionState.Cruising);
            }
        }

        private void SetMotionState(VehicleMotionState newState)
        {
            if (MotionState == newState)
            {
                return;
            }

            MotionState = newState;
            Action<VehicleController, VehicleMotionState> handler =
                MotionStateChanged;
            if (handler != null)
            {
                handler(this, newState);
            }
        }
    }
}

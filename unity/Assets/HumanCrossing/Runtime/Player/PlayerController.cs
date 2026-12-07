using HumanCrossing.Input;
using UnityEngine;

namespace HumanCrossing.Player
{
    [RequireComponent(typeof(CharacterController))]
    public sealed class PlayerController : MonoBehaviour
    {
        [SerializeField, Min(0.1f)] private float walkSpeed = 2.2f;
        [SerializeField, Min(0.1f)] private float runSpeed = 4.5f;
        [SerializeField, Min(0.1f)] private float backwardSpeed = 1.6f;
        [SerializeField, Min(0f)] private float gravity = 20f;
        [SerializeField, Min(0.1f)] private float movementAcceleration = 14f;
        [SerializeField, Min(0.1f)] private float movementDeceleration = 18f;
        [Tooltip("Opt-in: keep body facing during near-stop commands; translation and action scale are unchanged.")]
        [SerializeField] private bool stabilizeFacingNearStop;
        [SerializeField, Min(0f)] private float facingUpdateMinimumSpeedMps = 0.05f;
        [Tooltip("Risk115 test only: recover logical facing after sustained +X motion against the body. Preserves -X backsteps.")]
        [SerializeField] private bool recoverFacingWhenResumingCrossing;
        [Tooltip("Require sustained measured ground-plane displacement before normal body turns. Backsteps and crossing recovery remain separate.")]
        [SerializeField] private bool useMeasuredMovementForFacing;

        private CharacterController characterController;
        private ILocomotionInput locomotionInput;
        private float verticalVelocity;
        private bool remoteReplica;
        private Vector3 remoteVelocity;
        private Vector3 roomScaleVelocity;
        private bool environmentFailureHalt;
        private float crossingFacingRecoverySeconds;
        private LocomotionResolver.MeasuredFacingEvidence measuredFacingEvidence;
        public bool RoomScaleControlActive { get; private set; }

        public Vector2 CurrentVelocityCommand { get; private set; }
        public Vector3 DesiredPlanarVelocity { get; private set; }
        public bool IsRunning { get; private set; }
        public bool IsMovingBackward { get; private set; }
        public PedestrianAction CurrentAction { get; private set; }
        public Vector3 FacingDirection { get; private set; } = Vector3.right;
        public int ResetVersion { get; private set; }
        public float WalkSpeed { get { return walkSpeed; } }
        public float RunSpeed { get { return runSpeed; } }
        public float BackwardSpeed { get { return backwardSpeed; } }
        public bool StabilizeFacingNearStop => stabilizeFacingNearStop;
        public float FacingUpdateMinimumSpeedMps => facingUpdateMinimumSpeedMps;

        public bool CanUpdateFacing(Vector3 requestedVelocity)
        {
            if(!stabilizeFacingNearStop)return requestedVelocity.sqrMagnitude>0f;
            double threshold=Mathf.Max(0f,facingUpdateMinimumSpeedMps);
            double squared=(double)requestedVelocity.x*requestedVelocity.x+
                (double)requestedVelocity.y*requestedVelocity.y+(double)requestedVelocity.z*requestedVelocity.z;
            return squared>threshold*threshold;
        }
        public Vector3 CurrentVelocity
        {
            get
            {
                if (remoteReplica) return remoteVelocity;
                if (RoomScaleControlActive) return roomScaleVelocity;
                return characterController != null
                    ? characterController.velocity
                    : Vector3.zero;
            }
        }

        private void Awake()
        {
            characterController = GetComponent<CharacterController>();
            if (locomotionInput == null)
            {
                locomotionInput = CreateJoystickInput();
            }
        }

        private void OnDisable() => ClearFacingEvidence();

        private void ClearFacingEvidence()
        {
            crossingFacingRecoverySeconds = 0f;
            measuredFacingEvidence = default;
        }

        private void Update()
        {
            if (remoteReplica) return;
            if (environmentFailureHalt)
            {
                characterController.Move(Vector3.zero);
                return;
            }
            if (RoomScaleControlActive)
            {
                // XR displacement is applied once in LateUpdate. Do not also
                // move from the recorded/heuristic action (would double speed).
                ApplyGravity();
                characterController.Move(Vector3.up * verticalVelocity * Time.deltaTime);
                return;
            }
            CurrentVelocityCommand = Vector2.ClampMagnitude(
                locomotionInput.VelocityCommand,
                1f);
            Vector3 targetPlanarVelocity =
                LocomotionResolver.ResolveDesiredVelocity(
                    CurrentVelocityCommand,
                    FacingDirection,
                    runSpeed,
                    backwardSpeed,
                    out bool movingBackward);
            float response = targetPlanarVelocity.sqrMagnitude >
                DesiredPlanarVelocity.sqrMagnitude
                ? movementAcceleration
                : movementDeceleration;
            if (Vector3.Dot(
                    targetPlanarVelocity,
                    DesiredPlanarVelocity) < 0f)
            {
                response = movementDeceleration;
            }

            DesiredPlanarVelocity = Vector3.MoveTowards(
                DesiredPlanarVelocity,
                targetPlanarVelocity,
                response * Time.deltaTime);
            bool retainBackwardWhileStopping =
                targetPlanarVelocity.sqrMagnitude <= 0.0001f &&
                IsMovingBackward &&
                DesiredPlanarVelocity.sqrMagnitude > 0.0001f;
            IsMovingBackward =
                (movingBackward || retainBackwardWhileStopping) &&
                DesiredPlanarVelocity.sqrMagnitude > 0f;
            IsRunning =
                !IsMovingBackward &&
                DesiredPlanarVelocity.magnitude > walkSpeed + 0.01f;

            bool mayTurnNormally = !movingBackward && CanUpdateFacing(targetPlanarVelocity);
            if (!useMeasuredMovementForFacing && mayTurnNormally)
            {
                FacingDirection = targetPlanarVelocity.normalized;
            }

            CurrentAction = ResolveAction(DesiredPlanarVelocity.sqrMagnitude > 0f);

            ApplyGravity();

            Vector3 motion =
                DesiredPlanarVelocity + (Vector3.up * verticalVelocity);
            float dt = Time.deltaTime;
            Vector3 beforeMove = useMeasuredMovementForFacing ? transform.position : Vector3.zero;
            int resetVersionBeforeMove = ResetVersion;
            characterController.Move(motion * dt);

            if (useMeasuredMovementForFacing)
            {
                if (mayTurnNormally && !IsMovingBackward && !environmentFailureHalt && resetVersionBeforeMove == ResetVersion)
                {
                    if (measuredFacingEvidence.TryUpdate(
                        targetPlanarVelocity, transform.position - beforeMove, dt, out Vector3 observedFacing))
                        FacingDirection = observedFacing;
                }
                else measuredFacingEvidence = default;
            }

            // Use the movement that actually happened, not just a positive
            // command (which may have been blocked or still decelerating).
            if (recoverFacingWhenResumingCrossing)
            {
                if (!IsMovingBackward)
                {
                    crossingFacingRecoverySeconds = 0f;
                }
                else if (LocomotionResolver.ShouldRecoverCrossingFacing(
                    targetPlanarVelocity, CurrentVelocity, FacingDirection,
                    dt, ref crossingFacingRecoverySeconds))
                {
                    FacingDirection = targetPlanarVelocity.normalized;
                    IsMovingBackward = false;
                    IsRunning = DesiredPlanarVelocity.magnitude > walkSpeed + 0.01f;
                    CurrentAction = ResolveAction(DesiredPlanarVelocity.sqrMagnitude > 0f);
                }
            }
        }

        private void ApplyGravity()
        {
            if (characterController.isGrounded && verticalVelocity < 0f)
            {
                verticalVelocity = -1f;
            }
            else
            {
                verticalVelocity -= gravity * Time.deltaTime;
            }

        }

        public void ResetTo(Vector3 worldPosition)
        {
            if (remoteReplica) return;
            if (characterController == null)
            {
                characterController = GetComponent<CharacterController>();
            }

            bool wasEnabled = characterController.enabled;
            characterController.enabled = false;
            transform.position = worldPosition;
            transform.rotation = Quaternion.identity;
            characterController.enabled = wasEnabled;

            verticalVelocity = 0f;
            environmentFailureHalt = false;
            ClearFacingEvidence();
            roomScaleVelocity = Vector3.zero;
            CurrentVelocityCommand = Vector2.zero;
            DesiredPlanarVelocity = Vector3.zero;
            IsRunning = false;
            IsMovingBackward = false;
            CurrentAction = PedestrianAction.Wait;
            FacingDirection = Vector3.right;
            ResetVersion++;
        }

        /// <summary>Optional recorded reset facing; ordinary one-argument resets remain +X.</summary>
        public void ResetTo(Vector3 worldPosition, Vector3 recordedFacing)
        {
            recordedFacing.y = 0f;
            if (float.IsNaN(recordedFacing.x) || float.IsNaN(recordedFacing.z) ||
                float.IsInfinity(recordedFacing.x) || float.IsInfinity(recordedFacing.z) ||
                recordedFacing.sqrMagnitude < 0.0001f)
                throw new System.ArgumentException("A finite nonzero planar reset facing is required.");
            ResetTo(worldPosition);
            FacingDirection = recordedFacing.normalized;
        }

        /// <summary>Hold the failed pose until the normal reward/end/reset lifecycle runs.</summary>
        public void HaltForEnvironmentFailure()
        {
            environmentFailureHalt = true;
            ClearFacingEvidence();
            verticalVelocity = 0f;
            roomScaleVelocity = Vector3.zero;
            CurrentVelocityCommand = Vector2.zero;
            DesiredPlanarVelocity = Vector3.zero;
            IsRunning = false; IsMovingBackward = false; CurrentAction = PedestrianAction.Wait;
        }

        public void SetLocomotionInput(ILocomotionInput input)
        {
            // OnActionReceived reasserts the same ML-Agents input every
            // decision. This is not a change of owner or a break in motion.
            if (input != null && object.ReferenceEquals(locomotionInput, input)) return;
            ClearFacingEvidence();
            locomotionInput = input ?? CreateJoystickInput();
        }

        /// <summary>
        /// Applies a world-space displacement supplied by an external tracking
        /// source such as a room-scale XR headset. CharacterController.Move is
        /// used so road, vehicle and trigger collisions remain authoritative.
        /// </summary>
        public void MoveByExternalDisplacement(Vector3 worldDisplacement)
        {
            MoveByExternalDisplacement(worldDisplacement, Time.deltaTime);
        }

        public void MoveByExternalDisplacement(Vector3 worldDisplacement, float deltaTime)
        {
            if (remoteReplica || environmentFailureHalt) return;
            if (!IsFinite(worldDisplacement.x) || !IsFinite(worldDisplacement.y) || !IsFinite(worldDisplacement.z))
                worldDisplacement = Vector3.zero;
            if (worldDisplacement.sqrMagnitude <= 0.0000001f)
            {
                if (RoomScaleControlActive) UpdateRoomScaleMotion(Vector3.zero);
                return;
            }

            if (characterController == null)
            {
                characterController = GetComponent<CharacterController>();
            }

            Vector3 before = transform.position;
            if (characterController != null && characterController.enabled)
            {
                characterController.Move(worldDisplacement);
            }
            else
            {
                transform.position += worldDisplacement;
            }
            if (RoomScaleControlActive)
                UpdateRoomScaleMotion(deltaTime > 0f && IsFinite(deltaTime)
                    ? (transform.position - before) / deltaTime : Vector3.zero);
        }

        public void SetRoomScaleControl(bool active)
        {
            ClearFacingEvidence();
            RoomScaleControlActive = active;
            UpdateRoomScaleMotion(Vector3.zero);
        }

        private void UpdateRoomScaleMotion(Vector3 velocity)
        {
            velocity.y = 0f;
            roomScaleVelocity = velocity;
            DesiredPlanarVelocity = velocity;
            CurrentVelocityCommand = Vector2.ClampMagnitude(new Vector2(velocity.x, velocity.z) / runSpeed, 1f);
            bool moving = velocity.sqrMagnitude > 0.0001f;
            IsMovingBackward = moving && Vector3.Dot(velocity, FacingDirection) < -0.001f;
            IsRunning = moving && !IsMovingBackward && velocity.magnitude > walkSpeed + 0.01f;
            if (moving && !IsMovingBackward && CanUpdateFacing(velocity)) FacingDirection = velocity.normalized;
            CurrentAction = ResolveAction(moving);
        }

        private static bool IsFinite(float value) { return !float.IsNaN(value) && !float.IsInfinity(value); }

        public Vector3 ResolveDesiredVelocity(
            Vector2 command,
            out bool movingBackward)
        {
            return LocomotionResolver.ResolveDesiredVelocity(
                command,
                FacingDirection,
                runSpeed,
                backwardSpeed,
                out movingBackward);
        }

        public void SetRemoteReplica(bool active)
        {
            ClearFacingEvidence();
            remoteReplica = active;
            remoteVelocity = Vector3.zero;
        }

        public void ApplyRemoteState(Vector3 position, Quaternion rotation,
            Vector3 velocity, Vector2 command, Vector3 desired, Vector3 facing,
            bool running, bool backward, PedestrianAction action, int resetVersion)
        {
            if (!remoteReplica) return;
            transform.SetPositionAndRotation(position, rotation);
            remoteVelocity = velocity;
            CurrentVelocityCommand = command;
            DesiredPlanarVelocity = desired;
            FacingDirection = facing;
            IsRunning = running;
            IsMovingBackward = backward;
            CurrentAction = action;
            ResetVersion = resetVersion;
        }

        private JoystickLocomotionInput CreateJoystickInput()
        {
            float scale = runSpeed > 0f
                ? Mathf.Clamp01(walkSpeed / runSpeed)
                : 1f;
            return new JoystickLocomotionInput(scale);
        }

        private PedestrianAction ResolveAction(bool isMoving)
        {
            if (IsMovingBackward)
            {
                return PedestrianAction.StepBack;
            }

            if (!isMoving)
            {
                return PedestrianAction.Wait;
            }

            return IsRunning
                ? PedestrianAction.RunForward
                : PedestrianAction.WalkForward;
        }
    }
}

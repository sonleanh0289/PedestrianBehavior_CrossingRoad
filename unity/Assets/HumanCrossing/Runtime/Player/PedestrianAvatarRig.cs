using HumanCrossing.Training;
using UnityEngine;

namespace HumanCrossing.Player
{
    /// <summary>Visual-only Humanoid locomotion and tracked arms. Never moves the physics root.</summary>
    [DefaultExecutionOrder(200)]
    public sealed class PedestrianAvatarRig : MonoBehaviour
    {
        public static readonly HumanBodyBones[] SyncedBones = {
            HumanBodyBones.Hips, HumanBodyBones.Spine, HumanBodyBones.Chest,
            HumanBodyBones.Neck, HumanBodyBones.Head,
            HumanBodyBones.LeftShoulder, HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand,
            HumanBodyBones.RightShoulder, HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand,
            HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, HumanBodyBones.LeftToes,
            HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, HumanBodyBones.RightToes
        };
        [SerializeField] private Animator animator;
        [SerializeField] private Transform visualRoot;
        [SerializeField] private Renderer[] headRenderers;
        [Header("Footstep animation (visual only)")]
        [SerializeField, Min(0f)] private float locomotionBlendSeconds = 0.12f;
        [Header("VR neutral arms and calibration")]
        [SerializeField, Min(0f)] private float resetPoseHoldSeconds = 0.4f;
        [SerializeField, Min(1f)] private float trackingBlendSpeed = 12f;
        [SerializeField, Min(1f)] private float trackingSmoothing = 18f;
        // Shoulder-relative metres: outward, down, forward. Positions from controllers remain 1:1.
        [SerializeField] private Vector3 neutralWristOffset = new Vector3(0.08f, -0.36f, 0.24f);
        private PlayerController player;
        private PicoControllerTeleop controls;
        private PredictedHandPose predictedHands;
        private PedestrianFirstPersonView view;
        private Quaternion headOffset = Quaternion.identity;
        private Arm leftArm, rightArm;
        private float neutralUntil;
        private bool hadVrView;
        private bool headMaskPrepared;
        private readonly System.Collections.Generic.List<Mesh> ownedHeadMeshes = new System.Collections.Generic.List<Mesh>();
        private int resetVersion = -1;
        private sealed class Arm
        {
            public bool right, calibrated, filtered;
            public Transform shoulder, upper, lower, hand;
            public Quaternion shoulderRest, upperRest, lowerRest, handRest;
            public Quaternion upperFrameOffset, lowerFrameOffset, gripOffset, trackingOffset;
            public Vector3 filteredPosition;
            public Quaternion filteredRotation;
            public float upperLength, lowerLength, weight;
        }
        public bool IsRemote { get; private set; }
        public bool NeutralPoseActive => Time.unscaledTime < neutralUntil;
        public bool LeftWristCalibrated => leftArm != null && leftArm.calibrated;
        public bool RightWristCalibrated => rightArm != null && rightArm.calibrated;
        public Animator Animator => animator;
        public Transform VisualRoot => visualRoot;
        public Renderer[] HeadRenderers => headRenderers ?? new Renderer[0];
        public float AnimationPlanarSpeed { get; private set; }
        public Transform Bone(HumanBodyBones bone) => animator != null && animator.isHuman ? animator.GetBoneTransform(bone) : null;
        public void Configure(Animator value, Transform root, Renderer[] heads) { animator = value; visualRoot = root; headRenderers = heads; }
        private void Awake()
        {
            player = GetComponentInParent<PlayerController>();
            if (animator == null) animator = GetComponent<Animator>();
            if (animator != null) { animator.applyRootMotion = false; animator.cullingMode = AnimatorCullingMode.AlwaysAnimate; }
            Transform head = Bone(HumanBodyBones.Head);
            if (head != null && visualRoot != null) headOffset = Quaternion.Inverse(visualRoot.rotation) * head.rotation;
            EnsureFirstPersonHeadMeshes();
            leftArm = InitializeArm(false); rightArm = InitializeArm(true);
            ResetHandPose();
        }
        public void EnsureFirstPersonHeadMeshes()
        {
            if (headMaskPrepared) return;
            Transform head = Bone(HumanBodyBones.Head), neck = Bone(HumanBodyBones.Neck);
            if (head == null) return;
            var heads = new System.Collections.Generic.List<Renderer>(HeadRenderers);
            foreach (SkinnedMeshRenderer skin in GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                if (heads.Contains(skin)) continue;
                var face = AvatarHeadMask.SeparateRemainingFace(skin,head,neck,out Mesh bodyMesh,out Mesh faceMesh);
                if (face == null) continue;
                heads.Add(face); ownedHeadMeshes.Add(bodyMesh); ownedHeadMeshes.Add(faceMesh);
            }
            headRenderers = heads.ToArray(); headMaskPrepared = true;
        }
        private void OnDestroy()
        {
            foreach (Mesh mesh in ownedHeadMeshes)
                if (mesh != null) { if (Application.isPlaying) Destroy(mesh); else DestroyImmediate(mesh); }
            ownedHeadMeshes.Clear();
        }
        private Quaternion GripOffset(bool right)
        {
            Transform hand = Bone(right ? HumanBodyBones.RightHand : HumanBodyBones.LeftHand);
            Transform finger = Bone(right ? HumanBodyBones.RightMiddleProximal : HumanBodyBones.LeftMiddleProximal);
            Transform lower = Bone(right ? HumanBodyBones.RightLowerArm : HumanBodyBones.LeftLowerArm);
            if (hand == null || lower == null) return Quaternion.identity;
            Vector3 forward = finger != null ? finger.position - hand.position : hand.position - lower.position;
            Transform index = Bone(right ? HumanBodyBones.RightIndexProximal : HumanBodyBones.LeftIndexProximal);
            Transform little = Bone(right ? HumanBodyBones.RightLittleProximal : HumanBodyBones.LeftLittleProximal);
            // Use the palm's own frame, not world-up (which rolls the mirrored left/right wrists differently).
            Vector3 palm = index != null && little != null
                ? Vector3.Cross(forward, index.position-little.position) * (right ? 1f : -1f)
                : visualRoot.right * (right ? -1f : 1f);
            if (Vector3.Cross(forward,palm).sqrMagnitude < 0.000001f) palm = visualRoot.forward;
            return forward.sqrMagnitude > 0.000001f ? Quaternion.Inverse(Quaternion.LookRotation(forward, palm)) * hand.rotation : Quaternion.identity;
        }
        private Arm InitializeArm(bool right)
        {
            var arm = new Arm { right = right,
                shoulder = Bone(right ? HumanBodyBones.RightShoulder : HumanBodyBones.LeftShoulder),
                upper = Bone(right ? HumanBodyBones.RightUpperArm : HumanBodyBones.LeftUpperArm),
                lower = Bone(right ? HumanBodyBones.RightLowerArm : HumanBodyBones.LeftLowerArm),
                hand = Bone(right ? HumanBodyBones.RightHand : HumanBodyBones.LeftHand) };
            if (arm.upper == null || arm.lower == null || arm.hand == null || visualRoot == null) return null;
            arm.upperLength = Vector3.Distance(arm.upper.position,arm.lower.position);
            arm.lowerLength = Vector3.Distance(arm.lower.position,arm.hand.position);
            arm.gripOffset = GripOffset(right);
            Vector3 target = NeutralTarget(arm);
            Vector3 hint = PicoTrackingMath.ResolveElbow(arm.upper.position,target,visualRoot.forward,!right);
            if (!PicoTrackingMath.TrySolveArm(arm.upper.position,target,hint,arm.upperLength,arm.lowerLength,
                out Vector3 elbow,out Vector3 wrist,out Vector3 normal)) return null;
            arm.upper.rotation = Quaternion.FromToRotation(arm.lower.position-arm.upper.position,elbow-arm.upper.position)*arm.upper.rotation;
            arm.lower.rotation = Quaternion.FromToRotation(arm.hand.position-arm.lower.position,wrist-arm.lower.position)*arm.lower.rotation;
            arm.hand.rotation = NeutralRotation(arm);
            arm.upperFrameOffset = Quaternion.Inverse(Quaternion.LookRotation(elbow-arm.upper.position,normal))*arm.upper.rotation;
            arm.lowerFrameOffset = Quaternion.Inverse(Quaternion.LookRotation(wrist-elbow,normal))*arm.lower.rotation;
            arm.shoulderRest = arm.shoulder != null ? arm.shoulder.localRotation : Quaternion.identity;
            arm.upperRest = arm.upper.localRotation; arm.lowerRest = arm.lower.localRotation; arm.handRest = arm.hand.localRotation;
            return arm;
        }
        private Vector3 NeutralTarget(Arm arm) => arm.upper.position + visualRoot.right*(neutralWristOffset.x*(arm.right ? 1f : -1f))
            + visualRoot.up*neutralWristOffset.y + visualRoot.forward*neutralWristOffset.z;
        private Quaternion NeutralRotation(Arm arm) => Quaternion.LookRotation(visualRoot.forward,
            visualRoot.right*(arm.right ? -1f : 1f))*arm.gripOffset;
        private void RestoreArm(Arm arm)
        {
            if (arm.shoulder != null) arm.shoulder.localRotation = arm.shoulderRest;
            arm.upper.localRotation = arm.upperRest; arm.lower.localRotation = arm.lowerRest; arm.hand.localRotation = arm.handRest;
        }
        /// <summary>Reset only visuals/calibration; never change tracking positions, physics or demo state.</summary>
        public void ResetHandPose()
        {
            if (IsRemote) return;
            neutralUntil = Time.unscaledTime + resetPoseHoldSeconds;
            foreach (Arm arm in new[] { leftArm, rightArm })
            {
                if (arm == null) continue;
                arm.calibrated = arm.filtered = false; arm.weight = 0f;
                RestoreArm(arm);
                SolveArm(arm,NeutralTarget(arm),NeutralRotation(arm),1f);
            }
        }
        public void SetRemote(bool value)
        {
            IsRemote = value;
            if (animator != null) animator.enabled = !value;
        }

        internal void ApplyIndependentHeadLook(Quaternion cameraRotation)
        {
            if (IsRemote || !isActiveAndEnabled || player == null || !player.IndependentRoomScaleBodyFacing) return;
            Transform head = Bone(HumanBodyBones.Head);
            if (head != null) head.rotation = cameraRotation * headOffset;
        }
        private void Update()
        {
            if (IsRemote || player == null || animator == null || visualRoot == null) return;
            // Local locomotion owns its Animator; remote/replay drivers are excluded above or disable this rig.
            animator.enabled = true;
            animator.applyRootMotion = false;
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            animator.speed = 1f;
            if (resetVersion != player.ResetVersion)
            {
                resetVersion = player.ResetVersion;
                animator.Rebind(); animator.Update(0f);
                visualRoot.rotation = Quaternion.LookRotation(player.FacingDirection, Vector3.up);
                ResetHandPose();
            }
            if (view == null) view = player.GetComponent<PedestrianFirstPersonView>();
            bool vr = view != null && view.enabled && view.FirstPersonActive && view.ViewCamera != null;
            if (vr && !hadVrView) ResetHandPose();
            hadVrView = vr;
            Vector3 forward = vr && !player.IndependentRoomScaleBodyFacing
                ? Vector3.ProjectOnPlane(view.ViewCamera.transform.forward, Vector3.up)
                : player.FacingDirection;
            // Legacy VR visuals follow HMD yaw. Head/body recording uses the
            // same body heading here and in the logs; only the head follows HMD.
            if ((vr || !player.IsMovingBackward) && forward.sqrMagnitude > 0.0001f)
                visualRoot.rotation = Quaternion.Slerp(visualRoot.rotation,
                    Quaternion.LookRotation(forward, Vector3.up), 1f - Mathf.Exp(-12f * Time.unscaledDeltaTime));
            Vector3 velocity = player.CurrentVelocity; velocity.y = 0f;
            AnimationPlanarSpeed=velocity.magnitude;
            AvatarLocomotion.Resolve(AnimationPlanarSpeed,player.IsMovingBackward,out float blendSpeed,out float playbackRate);
            // Speed selects idle/walk/run; GaitRate matches the cycle cadence to actual speed.
            // Negative playback gives a backward gait without rotating the physics root.
            animator.SetFloat("Speed",blendSpeed,locomotionBlendSeconds,Time.deltaTime);
            animator.SetFloat("GaitRate",playbackRate);
        }
        private void LateUpdate()
        {
            if (IsRemote || player == null || animator == null || !animator.isHuman) return;
            if (predictedHands == null) predictedHands = player.GetComponent<PredictedHandPose>();
            if (predictedHands != null && predictedHands.isActiveAndEnabled)
            {
                // XYZ drives the wrist target; preserve neutral orientation and existing reach limits.
                UpdateArm(leftArm, true, player.transform.TransformPoint(predictedHands.LeftLocal), Quaternion.identity, true);
                UpdateArm(rightArm, true, player.transform.TransformPoint(predictedHands.RightLocal), Quaternion.identity, true);
                return;
            }
            if (controls == null) controls = player.GetComponent<PicoControllerTeleop>();
            if (view == null) view = player.GetComponent<PedestrianFirstPersonView>();
            UpdateArm(leftArm,controls != null && controls.LeftTracked,controls != null ? controls.LeftPosition : Vector3.zero,
                controls != null ? controls.LeftRotation : Quaternion.identity);
            UpdateArm(rightArm,controls != null && controls.RightTracked,controls != null ? controls.RightPosition : Vector3.zero,
                controls != null ? controls.RightRotation : Quaternion.identity);
            Transform head = Bone(HumanBodyBones.Head);
            if (head != null && !player.IndependentRoomScaleBodyFacing &&
                view != null && view.FirstPersonActive && view.ViewCamera != null)
                head.rotation = view.ViewCamera.transform.rotation * headOffset;
        }
        private void UpdateArm(Arm arm, bool tracked, Vector3 target, Quaternion rotation, bool positionOnly = false)
        {
            if (arm == null) return;
            bool vr = view != null && view.enabled && view.FirstPersonActive;
            if (!vr && !tracked && arm.weight < 0.001f && !NeutralPoseActive) return; // Keep desktop locomotion arm animation.
            // Start every solve from a known pose, not the last IK/Animator result. Prevent accumulated roll.
            RestoreArm(arm);
            Vector3 neutral = NeutralTarget(arm); Quaternion neutralRotation = NeutralRotation(arm);
            SolveArm(arm,neutral,neutralRotation,1f);
            if (NeutralPoseActive) return;
            if (!tracked) arm.calibrated = false;
            else if (!arm.calibrated)
            {
                // Each wrist has its own mirrored bone axes. Treat the first controller orientation as neutral.
                arm.trackingOffset = Quaternion.Inverse(rotation)*neutralRotation;
                arm.calibrated = true;
                if (!arm.filtered) { arm.filteredPosition = neutral; arm.filteredRotation = neutralRotation; }
                arm.filtered = true;
            }
            float blend = 1f-Mathf.Exp(-trackingBlendSpeed*Time.unscaledDeltaTime);
            arm.weight = Mathf.Lerp(arm.weight,tracked ? 1f : 0f,blend);
            if (tracked)
            {
                float filter = 1f-Mathf.Exp(-trackingSmoothing*Time.unscaledDeltaTime);
                arm.filteredPosition = Vector3.Lerp(arm.filteredPosition,target,filter);
                arm.filteredRotation = positionOnly ? neutralRotation : Quaternion.Slerp(arm.filteredRotation,rotation*arm.trackingOffset,filter);
            }
            if (arm.filtered && arm.weight > 0.001f) SolveArm(arm,arm.filteredPosition,arm.filteredRotation,arm.weight);
            if (!tracked && arm.weight <= 0.001f) arm.filtered = false;
        }
        private void SolveArm(Arm arm, Vector3 target, Quaternion rotation, float weight)
        {
            Vector3 hint = PicoTrackingMath.ResolveElbow(arm.upper.position,target,visualRoot.forward,!arm.right);
            if (!PicoTrackingMath.TrySolveArm(arm.upper.position,target,hint,arm.upperLength,arm.lowerLength,
                out Vector3 elbow,out Vector3 wrist,out Vector3 normal)) return;
            Quaternion upper = Quaternion.LookRotation(elbow-arm.upper.position,normal)*arm.upperFrameOffset;
            Quaternion lower = Quaternion.LookRotation(wrist-elbow,normal)*arm.lowerFrameOffset;
            arm.upper.rotation = Quaternion.Slerp(arm.upper.rotation,upper,weight);
            arm.lower.rotation = Quaternion.Slerp(arm.lower.rotation,lower,weight);
            arm.hand.rotation = Quaternion.Slerp(arm.hand.rotation,rotation,weight);
        }
        // Explicit offline replay API: no smoothing, tracking state or physics changes.
        public Quaternion RecordedHandRotationOffset(bool right, Quaternion firstControllerLocalRotation)
        {
            Arm arm=right?rightArm:leftArm;
            if(arm==null || player==null) return Quaternion.identity;
            var neutralLocal=Quaternion.Inverse(player.transform.rotation)*NeutralRotation(arm);
            return Quaternion.Inverse(firstControllerLocalRotation)*neutralLocal;
        }
        public void ApplyRecordedHandPose(bool right, Vector3 position, Quaternion rotation)
        {
            Arm arm=right?rightArm:leftArm;
            if(arm==null) return;
            RestoreArm(arm);
            SolveArm(arm,position,rotation,1f);
        }
    }
}

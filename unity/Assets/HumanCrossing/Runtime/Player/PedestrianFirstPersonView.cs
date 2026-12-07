using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;

namespace HumanCrossing.Player
{
    /// <summary>
    /// Moves the scene camera to the pedestrian's eyes while an XR display is
    /// running. The desktop/training camera is left untouched when XR is off.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class PedestrianFirstPersonView : MonoBehaviour
    {
        private const string ViewOriginName = "VR First Person Origin";

        [SerializeField] private Camera viewCamera;
        [SerializeField] private Transform headVisual;
        [SerializeField, Min(0.5f)] private float eyeHeight = 1.62f;
        [SerializeField, Range(0f,0.2f)] private float eyeForwardOffset = 0.06f;
        [SerializeField, Min(0.01f)] private float nearClipPlane = 0.05f;
        [SerializeField] private bool hideHeadInVr = true;
        [SerializeField] private bool normalizePedestrianHeight = true;
        [SerializeField, Range(0.5f, 1f)] private float humanoidScale = 0.82f;
        [SerializeField, Min(1f)] private float controllerHeight = 1.78f;
        [SerializeField, Min(0.1f)] private float controllerRadius = 0.34f;
        [SerializeField] private bool movePedestrianWithHeadset = true;
        [SerializeField, Min(0.01f)] private float roomScaleGain = 2f;
        [SerializeField, Min(0.05f)] private float maxTrackedStep = 0.35f;
        [SerializeField] private bool forceFirstPersonWithoutXr;

        private readonly List<XRDisplaySubsystem> displays =
            new List<XRDisplaySubsystem>();
        private readonly List<Renderer> hiddenHeadRenderers =
            new List<Renderer>();

        private PlayerController player;
        private PedestrianAvatarRig avatar;
        private Transform viewOrigin;
        private InputDevice headDevice;
        private Vector3 initialTrackedPosition;
        private Vector3 previousTrackedPosition;
        private bool hasInitialTrackedPosition;
        private bool hasPreviousTrackedPosition;
        private bool firstPersonActive;
        private bool recenterPending;
        private int observedResetVersion = -1;
        public bool RecenterPending => recenterPending;

        public bool FirstPersonActive
        {
            get { return firstPersonActive; }
        }
        public Camera ViewCamera { get { return viewCamera; } }

        public void RequestTrackingRecenter()
        {
            recenterPending = true;
            hasPreviousTrackedPosition = false;
        }

        // Public pose path also permits regression testing without connected XR hardware.
        public bool TryRecenterFromTrackedPose(Vector3 position, Quaternion rotation)
        {
            if (!firstPersonActive || viewOrigin == null || viewCamera == null || !PicoTrackingMath.Finite(position) ||
                !PicoTrackingMath.TryResolveRecenterYaw(rotation, transform.InverseTransformDirection(Vector3.right), out Quaternion yaw))
                return false;
            viewOrigin.localPosition = Vector3.zero;
            viewOrigin.localRotation = yaw;
            initialTrackedPosition = previousTrackedPosition = position;
            hasInitialTrackedPosition = hasPreviousTrackedPosition = true;
            viewCamera.transform.localRotation = rotation;
            viewCamera.transform.localPosition = PicoTrackingMath.ResolveEyeLocalPosition(eyeHeight, eyeForwardOffset, rotation);
            observedResetVersion = player != null ? player.ResetVersion : observedResetVersion;
            recenterPending = false;
            if (player != null && movePedestrianWithHeadset) player.MoveByExternalDisplacement(Vector3.zero);
            ApplyIndependentAvatarHead();
            return true;
        }

        public bool TryGetControllerWorldPose(Vector3 trackedPosition, Quaternion trackedRotation,
            out Vector3 worldPosition, out Quaternion worldRotation)
        {
            worldPosition = Vector3.zero;
            worldRotation = Quaternion.identity;
            if (!firstPersonActive || recenterPending || viewOrigin == null || viewCamera == null) return false;
            if (!headDevice.isValid) headDevice = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            if (headDevice.TryGetFeatureValue(CommonUsages.isTracked, out bool tracked) && !tracked) return false;
            if (!headDevice.isValid || !headDevice.TryGetFeatureValue(CommonUsages.devicePosition, out Vector3 headPosition)) return false;
            return PicoTrackingMath.TryResolveControllerPose(viewCamera.transform.position, viewOrigin.rotation,
                headPosition, trackedPosition, trackedRotation, out worldPosition, out worldRotation);
        }

        public void Configure(Camera camera, Transform newHeadVisual)
        {
            viewCamera = camera;
            headVisual = newHeadVisual;
        }

        public void ApplyRecommendedBodyDimensions()
        {
            if (!normalizePedestrianHeight)
            {
                return;
            }

            eyeHeight = 1.62f;
            roomScaleGain = 2f;

            Transform humanoid = transform.Find("Humanoid");
            if (humanoid != null && GetComponentInChildren<PedestrianAvatarRig>(true) == null)
            {
                humanoid.localScale = Vector3.one * humanoidScale;
            }

            CharacterController controller =
                GetComponent<CharacterController>();
            if (controller != null)
            {
                controller.height = controllerHeight;
                controller.center = new Vector3(
                    0f,
                    controllerHeight * 0.5f,
                    0f);
                controller.radius = Mathf.Min(
                    controllerRadius,
                    controllerHeight * 0.5f);
            }
        }

        private void Awake()
        {
            player = GetComponent<PlayerController>();

            if (viewCamera == null)
            {
                viewCamera = Camera.main;
            }

            if (headVisual == null)
            {
                headVisual = transform.Find("Humanoid/Head");
            }
        }

        private void Update()
        {
            if (!firstPersonActive && ShouldUseFirstPerson())
            {
                TryActivateFirstPerson();
            }
        }

        private void LateUpdate()
        {
            if (firstPersonActive)
            {
                ApplyHeadPose(true);
            }
        }

        private void OnEnable()
        {
            Application.onBeforeRender += ApplyHeadPoseBeforeRender;
            if (firstPersonActive && player != null) player.SetRoomScaleControl(movePedestrianWithHeadset);
        }

        private void OnDisable()
        {
            Application.onBeforeRender -= ApplyHeadPoseBeforeRender;
            if (player != null && firstPersonActive) player.SetRoomScaleControl(false);
        }

        private void ApplyHeadPoseBeforeRender()
        {
            if (firstPersonActive)
            {
                ApplyHeadPose(false);
            }
        }

        private bool ShouldUseFirstPerson()
        {
            if (forceFirstPersonWithoutXr)
            {
                return true;
            }

            displays.Clear();
            SubsystemManager.GetSubsystems(displays);
            for (int i = 0; i < displays.Count; i++)
            {
                if (displays[i] != null && displays[i].running)
                {
                    return true;
                }
            }

            return false;
        }

        private void TryActivateFirstPerson()
        {
            if (viewCamera == null)
            {
                viewCamera = Camera.main;
            }

            if (viewCamera == null)
            {
                return;
            }

            ApplyRecommendedBodyDimensions();

            headDevice = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            Quaternion initialHeadRotation = Quaternion.identity;
            bool hasTrackedRotation = headDevice.isValid &&
                headDevice.TryGetFeatureValue(
                    CommonUsages.deviceRotation,
                    out initialHeadRotation);

            // Wait for the first valid HMD pose so the initial real-world yaw
            // can be aligned with the pedestrian's forward direction.
            if (!forceFirstPersonWithoutXr && !hasTrackedRotation)
            {
                return;
            }

            GameObject originObject = new GameObject(ViewOriginName);
            viewOrigin = originObject.transform;
            viewOrigin.SetParent(transform, false);
            viewOrigin.localPosition = Vector3.zero;

            Vector3 pedestrianForward = player != null
                ? player.FacingDirection
                : Vector3.right;
            pedestrianForward.y = 0f;
            if (pedestrianForward.sqrMagnitude < 0.0001f)
            {
                pedestrianForward = Vector3.right;
            }

            if (PicoTrackingMath.TryResolveRecenterYaw(initialHeadRotation,
                transform.InverseTransformDirection(pedestrianForward), out Quaternion initialYaw))
                viewOrigin.localRotation = initialYaw;

            viewCamera.transform.SetParent(viewOrigin, false);
            viewCamera.transform.localRotation = initialHeadRotation;
            viewCamera.transform.localPosition = PicoTrackingMath.ResolveEyeLocalPosition(eyeHeight,eyeForwardOffset,initialHeadRotation);
            viewCamera.nearClipPlane = Mathf.Min(
                viewCamera.nearClipPlane,
                nearClipPlane);

            Vector3 trackedPosition = Vector3.zero;
            hasInitialTrackedPosition = headDevice.isValid &&
                headDevice.TryGetFeatureValue(
                    CommonUsages.devicePosition,
                    out trackedPosition);
            initialTrackedPosition = hasInitialTrackedPosition
                ? trackedPosition
                : Vector3.zero;
            previousTrackedPosition = initialTrackedPosition;
            hasPreviousTrackedPosition = hasInitialTrackedPosition;

            if (hideHeadInVr && headVisual != null)
            {
                Renderer[] renderers =
                    headVisual.GetComponentsInChildren<Renderer>(true);
                for (int i = 0; i < renderers.Length; i++)
                {
                    if (renderers[i].enabled)
                    {
                        hiddenHeadRenderers.Add(renderers[i]);
                        renderers[i].enabled = false;
                    }
                }
            }

            avatar = GetComponentInChildren<PedestrianAvatarRig>(true);
            if (avatar != null) avatar.EnsureFirstPersonHeadMeshes();
            if (hideHeadInVr && avatar != null)
                foreach (Renderer renderer in avatar.HeadRenderers)
                    if (renderer != null && renderer.enabled) { hiddenHeadRenderers.Add(renderer); renderer.enabled = false; }

            firstPersonActive = true;
            observedResetVersion = player != null ? player.ResetVersion : -1;
            if (player != null) player.SetRoomScaleControl(movePedestrianWithHeadset);
            ApplyHeadPose(false);
            Debug.Log(
                "PICO first-person view attached to Pedestrian at eye height " +
                eyeHeight.ToString("F2") + " m. Room-scale movement: " +
                movePedestrianWithHeadset + ".");
        }

        private void ApplyHeadPose(bool applyRoomScaleMovement)
        {
            if (viewCamera == null || viewOrigin == null)
            {
                return;
            }

            if (!headDevice.isValid)
            {
                headDevice = InputDevices.GetDeviceAtXRNode(XRNode.Head);
            }

            if (player != null && player.ResetVersion != observedResetVersion)
                RequestTrackingRecenter();
            if (recenterPending)
            {
                bool tracked = !headDevice.TryGetFeatureValue(CommonUsages.isTracked, out bool isTracked) || isTracked;
                bool recentered = headDevice.isValid && tracked &&
                    headDevice.TryGetFeatureValue(CommonUsages.devicePosition, out Vector3 resetPosition) &&
                    headDevice.TryGetFeatureValue(CommonUsages.deviceRotation, out Quaternion resetRotation) &&
                    TryRecenterFromTrackedPose(resetPosition, resetRotation);
                if (!recentered)
                {
                    // Wait for a valid pose; never replay the old tracking delta after a reset.
                    if (player != null && movePedestrianWithHeadset) player.MoveByExternalDisplacement(Vector3.zero);
                    return;
                }
            }

            Quaternion trackedRotation;
            if (headDevice.isValid &&
                headDevice.TryGetFeatureValue(
                    CommonUsages.deviceRotation,
                    out trackedRotation))
            {
                viewCamera.transform.localRotation = trackedRotation;
            }

            Vector3 trackedPosition;
            if (headDevice.isValid &&
                headDevice.TryGetFeatureValue(
                    CommonUsages.devicePosition,
                    out trackedPosition))
            {
                if (!hasInitialTrackedPosition)
                {
                    initialTrackedPosition = trackedPosition;
                    hasInitialTrackedPosition = true;
                }

                Vector3 relativePosition =
                    trackedPosition - initialTrackedPosition;

                if (movePedestrianWithHeadset &&
                    applyRoomScaleMovement &&
                    player != null)
                {
                    ApplyRoomScaleMovement(trackedPosition);
                }

                if (movePedestrianWithHeadset)
                {
                    // Horizontal movement is transferred to the pedestrian
                    // root. Only the physical crouch/stand offset remains on
                    // the camera, avoiding applying the movement twice.
                    viewCamera.transform.localPosition = PicoTrackingMath.ResolveEyeLocalPosition(
                        eyeHeight,eyeForwardOffset,viewCamera.transform.localRotation,relativePosition.y);
                }
                else
                {
                    viewCamera.transform.localPosition =
                        PicoTrackingMath.ResolveEyeLocalPosition(eyeHeight,eyeForwardOffset,viewCamera.transform.localRotation) + relativePosition;
                }
            }
            else
            {
                viewCamera.transform.localPosition = PicoTrackingMath.ResolveEyeLocalPosition(
                    eyeHeight,eyeForwardOffset,viewCamera.transform.localRotation);
                if (applyRoomScaleMovement && player != null && movePedestrianWithHeadset)
                    player.MoveByExternalDisplacement(Vector3.zero);
            }
            ApplyIndependentAvatarHead();
        }

        private void ApplyIndependentAvatarHead()
        {
            if (firstPersonActive && !recenterPending && avatar != null && viewCamera != null)
                avatar.ApplyIndependentHeadLook(viewCamera.transform.rotation);
        }

        private void ApplyRoomScaleMovement(Vector3 trackedPosition)
        {
            if (!hasPreviousTrackedPosition)
            {
                previousTrackedPosition = trackedPosition;
                hasPreviousTrackedPosition = true;
                return;
            }

            Vector3 trackedDelta =
                trackedPosition - previousTrackedPosition;
            previousTrackedPosition = trackedPosition;

            Vector3 horizontalDelta = new Vector3(
                trackedDelta.x,
                0f,
                trackedDelta.z);

            // A recenter or tracking recovery can report a large one-frame
            // jump. Ignore it instead of teleporting the pedestrian.
            if (horizontalDelta.magnitude > maxTrackedStep)
            {
                player.MoveByExternalDisplacement(Vector3.zero);
                return;
            }

            Vector3 worldDelta = viewOrigin.TransformDirection(
                horizontalDelta * roomScaleGain);
            worldDelta.y = 0f;
            player.MoveByExternalDisplacement(worldDelta);
        }

        [RuntimeInitializeOnLoadMethod(
            RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void InstallForExistingScenes()
        {
            PlayerController existingPlayer =
                Object.FindAnyObjectByType<PlayerController>();
            if (existingPlayer == null ||
                existingPlayer.GetComponent<PedestrianFirstPersonView>() != null)
            {
                return;
            }

            PedestrianFirstPersonView firstPerson =
                existingPlayer.gameObject.AddComponent<
                    PedestrianFirstPersonView>();
            firstPerson.Configure(
                Camera.main,
                existingPlayer.transform.Find("Humanoid/Head"));
        }
    }
}

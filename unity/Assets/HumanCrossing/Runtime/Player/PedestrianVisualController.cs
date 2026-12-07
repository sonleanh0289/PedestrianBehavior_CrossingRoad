using UnityEngine;

namespace HumanCrossing.Player
{
    public sealed class PedestrianVisualController : MonoBehaviour
    {
        [SerializeField] private PlayerController player;
        [SerializeField] private Transform visualRoot;
        [SerializeField] private Transform torso;
        [SerializeField] private Transform leftArm;
        [SerializeField] private Transform rightArm;
        [SerializeField] private Transform leftLeg;
        [SerializeField] private Transform rightLeg;
        [SerializeField, Min(0f)] private float turnSpeed = 12f;

        private float gaitPhase;
        private int observedResetVersion = -1;

        private void Update()
        {
            if (player == null || visualRoot == null)
            {
                return;
            }

            if (observedResetVersion != player.ResetVersion)
            {
                observedResetVersion = player.ResetVersion;
                visualRoot.rotation = Quaternion.LookRotation(
                    player.FacingDirection,
                    Vector3.up);
                gaitPhase = 0f;
                ApplyGait(0f);
                SetTorsoLean(0f);
            }

            Vector3 velocity = player.CurrentVelocity;
            Vector3 planarVelocity = new Vector3(velocity.x, 0f, velocity.z);
            bool isMoving = planarVelocity.sqrMagnitude > 0.01f;

            if (!player.IsMovingBackward)
            {
                Quaternion targetRotation = Quaternion.LookRotation(
                    player.FacingDirection,
                    Vector3.up);
                visualRoot.rotation = Quaternion.Slerp(
                    visualRoot.rotation,
                    targetRotation,
                    turnSpeed * Time.deltaTime);

            }

            if (isMoving)
            {
                float gaitSpeed = player.IsMovingBackward
                    ? 6f
                    : player.IsRunning ? 12f : 8f;
                float swingLimit = player.IsMovingBackward
                    ? 22f
                    : player.IsRunning ? 42f : 28f;
                gaitPhase +=
                    (player.IsMovingBackward ? -1f : 1f) *
                    gaitSpeed * Time.deltaTime;
                ApplyGait(Mathf.Sin(gaitPhase) * swingLimit);
                SetTorsoLean(player.IsMovingBackward ? -6f : 0f);
                return;
            }

            gaitPhase = 0f;
            ApplyGait(0f, 10f * Time.deltaTime);
            SetTorsoLean(0f, 10f * Time.deltaTime);
        }

        public void Configure(
            PlayerController newPlayer,
            Transform newVisualRoot,
            Transform newTorso,
            Transform newLeftArm,
            Transform newRightArm,
            Transform newLeftLeg,
            Transform newRightLeg)
        {
            player = newPlayer;
            visualRoot = newVisualRoot;
            torso = newTorso;
            leftArm = newLeftArm;
            rightArm = newRightArm;
            leftLeg = newLeftLeg;
            rightLeg = newRightLeg;
        }

        private void SetTorsoLean(float angle, float blend = 1f)
        {
            if (torso == null)
            {
                return;
            }

            torso.localRotation = Quaternion.Slerp(
                torso.localRotation,
                Quaternion.Euler(angle, 0f, 0f),
                Mathf.Clamp01(blend));
        }

        private void ApplyGait(float swing, float blend = 1f)
        {
            SetLocalSwing(leftArm, swing, blend);
            SetLocalSwing(rightArm, -swing, blend);
            SetLocalSwing(leftLeg, -swing, blend);
            SetLocalSwing(rightLeg, swing, blend);
        }

        private static void SetLocalSwing(
            Transform bodyPart,
            float angle,
            float blend)
        {
            if (bodyPart == null)
            {
                return;
            }

            Quaternion target = Quaternion.Euler(angle, 0f, 0f);
            bodyPart.localRotation = Quaternion.Slerp(
                bodyPart.localRotation,
                target,
                Mathf.Clamp01(blend));
        }
    }
}

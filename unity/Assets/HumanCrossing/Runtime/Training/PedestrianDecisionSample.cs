using UnityEngine;

namespace HumanCrossing.Training
{
    public sealed class PedestrianDecisionSample
    {
        public float[] Observations { get; private set; }
        public Vector3 Position { get; private set; }
        public Vector3 ActualVelocity { get; private set; }
        public Vector2 VelocityAction { get; private set; }
        public Vector3 DesiredVelocity { get; private set; }
        public Vector3 FacingDirection { get; private set; }
        public bool IsMovingBackward { get; private set; }

        public PedestrianDecisionSample(
            float[] observations,
            Vector3 position,
            Vector3 actualVelocity,
            Vector2 velocityAction,
            Vector3 desiredVelocity,
            Vector3 facingDirection,
            bool isMovingBackward)
        {
            Observations = observations != null
                ? (float[])observations.Clone()
                : new float[PedestrianObservationBuilder.ObservationSize];
            Position = position;
            ActualVelocity = actualVelocity;
            VelocityAction = Vector2.ClampMagnitude(velocityAction, 1f);
            DesiredVelocity = desiredVelocity;
            FacingDirection = facingDirection;
            IsMovingBackward = isMovingBackward;
        }
    }
}

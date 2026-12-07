using UnityEngine;

namespace HumanCrossing.Input
{
    public interface ILocomotionInput
    {
        /// <summary>
        /// World-space planar velocity command. X crosses the road and Y maps
        /// to world Z. The vector is normalized to a maximum magnitude of one.
        /// </summary>
        Vector2 VelocityCommand { get; }
    }
}

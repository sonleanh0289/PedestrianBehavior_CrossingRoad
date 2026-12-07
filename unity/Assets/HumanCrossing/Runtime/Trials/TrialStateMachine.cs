using System.Collections.Generic;

namespace HumanCrossing.Trials
{
    public sealed class TrialStateMachine
    {
        private static readonly Dictionary<TrialState, TrialState[]> AllowedTransitions =
            new Dictionary<TrialState, TrialState[]>
            {
                { TrialState.Preparing, new[] { TrialState.Running } },
                {
                    TrialState.Running,
                    new[]
                    {
                        TrialState.Success,
                        TrialState.Collision,
                        TrialState.Timeout,
                        TrialState.Fall,
                        TrialState.OutOfBounds,
                        TrialState.Resetting
                    }
                },
                { TrialState.Success, new[] { TrialState.Resetting } },
                { TrialState.Collision, new[] { TrialState.Resetting } },
                { TrialState.Timeout, new[] { TrialState.Resetting } },
                { TrialState.Fall, new[] { TrialState.Resetting } },
                { TrialState.OutOfBounds, new[] { TrialState.Resetting } },
                { TrialState.Resetting, new[] { TrialState.Preparing } }
            };

        public TrialState State { get; private set; }

        public TrialStateMachine(TrialState initialState = TrialState.Preparing)
        {
            State = initialState;
        }

        public bool CanTransitionTo(TrialState next)
        {
            TrialState[] allowed;
            if (!AllowedTransitions.TryGetValue(State, out allowed))
            {
                return false;
            }

            for (int i = 0; i < allowed.Length; i++)
            {
                if (allowed[i] == next)
                {
                    return true;
                }
            }

            return false;
        }

        public bool TryTransitionTo(TrialState next)
        {
            if (!CanTransitionTo(next))
            {
                return false;
            }

            State = next;
            return true;
        }

        public void ResetToPreparing()
        {
            State = TrialState.Preparing;
        }
    }
}

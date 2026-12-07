namespace HumanCrossing.Player
{
    public enum PedestrianAction
    {
        Wait = 0,
        WalkForward = 1,
        RunForward = 2,
        Stop = 3,
        StepBack = 4
    }

    public static class PedestrianActionExtensions
    {
        public static string ToLogValue(this PedestrianAction action)
        {
            switch (action)
            {
                case PedestrianAction.WalkForward:
                    return "walk_forward";
                case PedestrianAction.RunForward:
                    return "run_forward";
                case PedestrianAction.Stop:
                    return "stop";
                case PedestrianAction.StepBack:
                    return "step_back";
                default:
                    return "wait";
            }
        }
    }
}

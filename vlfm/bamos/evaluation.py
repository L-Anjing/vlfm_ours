"""Evaluation-only telemetry; never used by belief, visibility or frontier ranking."""


def install_distance_telemetry():
    from habitat.core.env import Env
    if getattr(Env.get_metrics, '_bamos_distance_telemetry', False):
        return
    original = Env.get_metrics

    def get_metrics(self):
        metrics = original(self)
        # Read the distance already accumulated by Habitat SPL, including the
        # final transition and changes in height. Original metrics are untouched.
        spl = self._task.measurements.measures.get('spl')
        distance = getattr(spl, '_agent_episode_distance', None)
        if distance is not None:
            metrics['bamos_eval_distance_traveled'] = float(distance)
        return metrics

    get_metrics._bamos_distance_telemetry = True
    Env.get_metrics = get_metrics

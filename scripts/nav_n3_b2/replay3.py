"""Replay N3-B2 formal trajectories to maps/frames and verify action/kinematics."""
from navdata_b2 import *
import base64
import json


def replay(g, i):
    target = data(g, i)
    if target.exists():
        return
    p = path(g, i)
    a = rows(p)
    cm = rows(p, 'common_observation')
    assert len(a) == len(cm)
    c, env = setup(i, 500)
    o = env.reset()
    m = newmap()
    dif, errors, kin = [], [], []
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.part')
    with tmp.open('wb') as f:
        for t, (r, h) in enumerate(zip(a, cm)):
            z = pose(o)
            err = np.linalg.norm(z[:2] - r['pose'])
            angle = np.abs(np.angle(np.exp(1j * (z[2] - r['heading']))))
            rgb = np.frombuffer(base64.b64decode(h['rgb_samples']), 'B').reshape(8, 8, 3)
            drift = np.abs(rgb.astype(float) - o['rgb'][20::60, 20::80, :3]).mean()
            assert err < .002 and angle < .001 and drift < 3, (g, i, t, err, angle, drift)
            errors.append([err, angle, drift])
            observe(m, o)
            if r['frontiers'] and r['mode'] == 'explore':
                if (np.shape(r['frontiers']) != m.frontiers.shape or
                        not np.allclose(r['frontiers'], m.frontiers, atol=.001)):
                    dif.append(t)
            record(f, m, o, t)
            act = r['action']
            o = env.step(act)
            q = pose(o)
            turn = {2: 1, 3: -1}.get(act, 0)
            pred = z[:2] + (act == 1) * sim.forward_step_size * np.array(
                [np.cos(z[2]), np.sin(z[2])])
            kin.append([act, int(r['collision']),
                        np.linalg.norm(q[:2] - pred),
                        abs(np.angle(np.exp(1j * (q[2] - z[2] -
                            turn * np.deg2rad(sim.turn_angle)))))])
    env.close()
    print('REPLAY', g, i, len(a), np.max(errors, 0), len(dif), flush=True)
    target.with_suffix('.json').write_text(json.dumps(dict(
        errors=np.max(errors, 0).tolist(), diff=dif, kin=kin)))
    tmp.replace(target)


if __name__ == '__main__':
    for i in tasks:
        replay('N3_B2', i)

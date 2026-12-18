import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import RL4Grid
from RL4Grid.temporal_state import advance,initialize


class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = RL4Grid.make()

    def setUp(self):
        self.obs, self.meta = self.env.reset(seed=13)

    def test_gym(self):
        wrapped = gym.make("RL4Grid/Dispatch-v2")
        check_env(wrapped.unwrapped,skip_render_check=True)
        wrapped.reset()
        self.assertTrue(wrapped.step(wrapped.unwrapped.reference_action())[-1]["valid"])
        wrapped.close()

    def test_replay(self):
        obs = self.obs
        self.assertEqual(self.meta["reserve_order"],("up_5min","up_20min","down_5min"))
        for i in range(292):
            self.assertTrue(self.env.observation_space.contains(obs))
            act = self.env.reference_action()
            self.assertTrue(self.env.action_space.contains(act))
            expected = obs["dispatch_load_p"]
            obs,r,term,tr,info = self.env.step(act)
            np.testing.assert_equal(expected,obs["load_p"])
            self.assertEqual((r,term,tr),(1.,False,i==291))
        self.assertTrue(info["terminal_obligations_closed"])
        with self.assertRaises(gym.error.ResetNeeded):
            self.env.step(act)

    def test_checkpoint(self):
        self.env.step(self.env.reference_action())
        s = self.env.get_snapshot()
        self.env.step(self.env.reference_action())
        obs = self.env.restore(s)
        self.assertEqual(obs["index"],1)
        s["state"].pg[:] = 0
        self.assertTrue(self.env.core.state.pg.sum()>0)
        with self.assertRaises(ValueError):
            self.env.restore(dict(s,binding={}))

    def test_reject(self):
        def invalid(change):
            obs,_ = self.env.reset()
            action = self.env.reference_action()
            change(action)
            result,r,term,tr,info = self.env.step(action)
            self.assertEqual((r,term,tr,info["state_mutated"]),(-1.,True,False,False))
            for k,x in obs.items():
                np.testing.assert_array_equal(result[k],x)
        invalid(lambda a:a.update(pg=np.array([1.,np.nan])))
        invalid(lambda a:a.update(commitment=[1,2]))
        invalid(lambda a:a.update(commands=[1,0]))
        invalid(lambda a:a.update(pg=a["pg"]+1.))
        invalid(lambda a:a.update(reserve_delta=np.zeros((3,2))))
        invalid(lambda a:a.update(pg=[1.]))
        invalid(lambda a:a.pop("reserve_delta"))

    def test_curtailment(self):
        act = self.env.reference_action()
        act["pg"] += [2.,-2.]
        obs,r,_,_,info = self.env.step(act)
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(r,1.-2./obs["renewable_available"].sum())
        self.assertAlmostEqual(info["curtailment_mw"],2.)

    def test_feasibility_short_horizon(self):
        env = RL4Grid.make(include_tail=False,reward_mode="feasibility")
        env.reset()
        for _ in range(288):
            _,r,term,tr,info = env.step(env.reference_action())
        self.assertEqual((r,term,tr),(0.,False,True))
        self.assertFalse(info["terminal_obligations_closed"])

    def test_start_countdown(self):
        lim = self.env.core.limits
        s = initialize(0,[0,1],[0.,10.],lim)
        s = advance(s,[0,1],[0.,10.],lim,[1,0])
        with self.assertRaises(ValueError):
            advance(s,[1,1],[10.,10.],lim)
        s = advance(s,[0,1],[0.,10.],lim)
        with self.assertRaises(ValueError):
            advance(s,[1,1],[11.,10.],lim)
        s = advance(s,[1,1],[10.,10.],lim)
        with self.assertRaises(ValueError):
            advance(s,[0,1],[0.,10.],lim)

    def test_catalog(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(task_id=1,case_sha256="1"*64,window_sha256="2"*64)
            catalog = root/"catalog.json"
            catalog.write_text(json.dumps(dict(schema="rl4grid.dispatch.v2",episodes=[row])))
            digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
            with patch.dict(os.environ,RL4GRID_DATASET=tmp,RL4GRID_DATASET_SHA256=digest):
                self.assertEqual(RL4Grid.catalog()[2][1],row)
                with self.assertRaises(ValueError):
                    RL4Grid.make(task_id=0)
                (root/"cases").mkdir()
                (root/"cases"/(row["case_sha256"]+".npz")).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    RL4Grid.make(task_id=1)
                catalog.write_text("{}")
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    RL4Grid.catalog()


if __name__ == "__main__":
    unittest.main()

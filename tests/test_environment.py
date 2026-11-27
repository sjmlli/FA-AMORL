"""Benchmark-only tests; no student scheduling algorithm is provided.
Run: python -m unittest discover -s tests -v
"""
import csv,math,tempfile,unittest
from pathlib import Path
from benchmark import Workflow,EventDrivenEnv,replay_schedule

ROOT=Path(__file__).resolve().parents[1]
INSTANCE=ROOT/'data'/'s1_big_tasks500_vms5_ccr1p0_rep1.json'
DEADLINES=ROOT/'deadlines'/'s1_big_tasks500_vms5_ccr1p0_rep1.csv'

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.w=Workflow(INSTANCE,DEADLINES)
    def test_inventory(self):
        self.assertEqual(len(list((ROOT/'data').glob('*.json'))),33)
        self.assertEqual(len(list((ROOT/'deadlines').glob('*.csv'))),33)
        self.assertEqual(len(self.w.tasks),500)
        self.assertEqual(len(self.w.vms),5)
    def test_complete_cartesian_candidates(self):
        e=EventDrivenEnv(self.w);s=e.observe()
        self.assertEqual(len(s['candidates']),len(s['ready_tasks'])*len(s['free_vms']))
        self.assertTrue(s['candidates'])
    def test_fork_is_independent(self):
        e=EventDrivenEnv(self.w);before=e.observe()
        other=e.fork();p=other.observe()['candidates'][0]
        other.step(p['task_id'],p['vm_id'])
        self.assertEqual(e.observe(),before)
        self.assertEqual(len(e.decisions),0)
    def test_invalid_task(self):
        e=EventDrivenEnv(self.w)
        self.assertRaises((ValueError,KeyError),e.step,'NOT_A_TASK',self.w.vm_ids[0])
    def test_every_schedule_and_replay(self):
        e=EventDrivenEnv(self.w)
        while not e.done:
            p=e.observe()['candidates'][0];e.step(p['task_id'],p['vm_id'])
        metrics=e.result()
        self.assertEqual(metrics['assignments'],500)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'schedule.csv';e.write_schedule(path)
            replay=replay_schedule(INSTANCE,DEADLINES,path)
            for name in ['makespan_s','energy_j','cost_cents','sla_tardiness_s']:
                self.assertTrue(math.isclose(metrics[name],replay[name],rel_tol=1e-11,abs_tol=1e-7))
            with path.open(newline='',encoding='utf-8') as infile:
                rows=list(csv.DictReader(infile))
            rows[0]['vm_id']='INVALID_VM'
            with path.open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
            with self.assertRaises((ValueError,KeyError)):
                replay_schedule(INSTANCE,DEADLINES,path)

if __name__=='__main__':unittest.main()

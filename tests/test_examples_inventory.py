"""Guard completeness and task granularity of the official examples inventory."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('examples_inventory', ROOT / 'tools/examples_inventory.py')
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class ExamplesInventoryTests(unittest.TestCase):
    def test_complete_git_tree_is_bound_to_commit(self):
        lock = inventory.load_lock()
        self.assertTrue(lock['commit_object'].startswith('tree ' + inventory.tree_hash(lock['entries']) + '\n'))
        self.assertEqual(inventory.git_hash('commit', lock['commit_object'].encode()), lock['commit'])

    def test_deleting_source_cannot_silently_shrink_inventory(self):
        lock = inventory.load_lock()
        lock['entries'].pop()
        with patch.object(Path, 'read_text', return_value=json.dumps(lock)):
            with self.assertRaisesRegex(ValueError, 'incomplete or changed'):
                inventory.load_lock()

    def test_changed_commit_is_rejected(self):
        lock = inventory.load_lock()
        lock['commit'] = '0' * 40
        with patch.object(Path, 'read_text', return_value=json.dumps(lock)):
            with self.assertRaisesRegex(ValueError, 'commit identity'):
                inventory.load_lock()

    def test_future_task_requires_classification(self):
        lock = copy.deepcopy(inventory.load_lock())
        lock['entries'].append({'path': 'training/new_task/main.py'})
        with self.assertRaisesRegex(ValueError, 'Unclassified'):
            inventory.grouped(lock)

    def test_every_script_candidate_belongs_to_exactly_one_task(self):
        lock = inventory.load_lock()
        groups = inventory.grouped(lock)
        candidates = [e['path'] for e in lock['entries'] if not inventory.exclusion(e['path'])]
        assigned = [p for scripts in groups.values() for p in scripts]
        self.assertCountEqual(assigned, candidates)
        self.assertEqual(len(assigned), len(set(assigned)))

    def test_variants_group_into_task_and_chat_stages_separate(self):
        groups = inventory.grouped(inventory.load_lock())
        sft = groups['applications/DeepSpeed-Chat/training/step1_supervised_finetuning']
        self.assertTrue(any('/llama2/' in p for p in sft))
        self.assertTrue(any('/opt/' in p for p in sft))
        self.assertIn('applications/DeepSpeed-Chat/training/step2_dpo_finetuning', groups)
        self.assertIn('training/autotuning/hf/bert-base/test_tune.sh', groups['training/autotuning'])
        self.assertIn('training/opsd/test_student_autotp_zero3.py', groups['training/opsd'])

    def test_pin_memory_scenarios_are_independent_tasks(self):
        groups = inventory.grouped(inventory.load_lock())
        parent = 'benchmarks/pin_memory'
        self.assertEqual(groups[parent], [parent + '/zero3_offload_bench.py'])
        for child in ('activation_offload', 'cpu_pin', 'deepcompile_activation',
                      'grad_offload', 'h2d_d2h', 'model_tensor_offload'):
            self.assertEqual(groups[parent + '/' + child], [parent + '/' + child + '/bench.py'])
        self.assertIsNotNone(inventory.exclusion(parent + '/common.py'))

    def test_new_pin_memory_scenarios_cannot_hide_under_parent(self):
        for path in ('benchmarks/pin_memory/new_scenario/bench.py',
                     'benchmarks/pin_memory/new_benchmark.py'):
            lock = copy.deepcopy(inventory.load_lock())
            lock['entries'].append({'path': path})
            with self.assertRaisesRegex(ValueError, 'Unclassified pinned-memory scenario'):
                inventory.grouped(lock)

    def test_infrastructure_and_helpers_are_not_tasks(self):
        for path in ('scripts/install.sh', 'training/cifar/tests/test_training.py',
                     'applications/DeepSpeed-Chat/setup.py',
                     'applications/DeepSpeed-Chat/dschat/rlhf/ppo_trainer.py'):
            self.assertIsNotNone(inventory.exclusion(path))
        groups = inventory.grouped(inventory.load_lock())
        self.assertNotIn('training/megatron', groups)  # README-only external reference.
        self.assertNotIn('deepnvme/zero_inference', groups)  # README points to actual inference task.

    def test_catalog_has_fixed_links_and_bilingual_task_names(self):
        lock = inventory.load_lock()
        for entry in inventory.catalog_entries():
            self.assertIn('/tree/' + lock['commit'] + '/', entry['url'])
            self.assertEqual(entry['kind'], 'example_directory')
            self.assertNotEqual(entry['title'], entry['title_en'])
            self.assertTrue(entry['scripts'])


if __name__ == '__main__':
    unittest.main()

"""Read-only audit of frozen selected checkpoints; no reserved final scenarios."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from .agent import DQNAgent
from .tabular import TabularAgent
from .environment import GridSpec, GridWorld
from .evaluation import evaluate_policy, summarize_episodes
from .planning import build_model, evaluate_model_policy, value_iteration, policy_callback
from .records import json_digest
from .study import validate_plan, matching_run, digest


def normalized(value):
    return json.loads(json.dumps(value, allow_nan=False))


def verify_episode_report(report, cfg):
    episodes = report['episodes']
    expected_seeds = list(range(cfg['evaluation_seed_start'], cfg['evaluation_seed_start'] + cfg['eval_episodes']))
    if report['scenario_seeds'] != expected_seeds or len(episodes) != cfg['eval_episodes']:
        raise ValueError('Monitoring scenario list differs from configuration.')
    spec = GridSpec.from_dict(cfg['grid'])
    if normalized(report['grid']) != normalized(spec.to_dict()) or report['gamma'] != cfg['gamma']:
        raise ValueError('Monitoring task differs from configuration.')
    if report['max_steps'] != cfg['max_steps_per_episode']:
        raise ValueError('Monitoring cap differs from configuration.')
    for i, episode in enumerate(episodes):
        length, outcome = episode['steps'], episode['outcome']
        if episode['episode_id'] != i or episode['scenario_seed'] != expected_seeds[i]:
            raise ValueError('Monitoring episode identity differs.')
        if not isinstance(length, int) or not 1 <= length <= report['max_steps']:
            raise ValueError('Invalid episode length.')
        terminal = outcome in ('goal', 'negative_terminal')
        if outcome not in ('goal', 'negative_terminal', 'timeout'):
            raise ValueError('Invalid episode outcome.')
        if episode['terminated'] != terminal or episode['truncated'] == terminal:
            raise ValueError('Terminal and timeout flags disagree.')
        if not terminal and length != report['max_steps']:
            raise ValueError('Timeout does not reach the declared cap.')
        if episode['start_pos'] != list(spec.start_pos):
            raise ValueError('Monitoring start differs.')
        if terminal:
            expected_end = spec.terminal_pos_rew if outcome == 'goal' else spec.terminal_pos_pen
            if episode['end_pos'] != list(expected_end):
                raise ValueError('Terminal position disagrees with outcome.')
        nonterminal = length - int(terminal)
        final_reward = 1. if outcome == 'goal' else -1. if outcome == 'negative_terminal' else 0.
        reward = spec.step_cost * nonterminal + final_reward
        discounted = spec.step_cost * math.fsum(cfg['gamma'] ** j for j in range(nonterminal))
        if terminal:
            discounted += final_reward * cfg['gamma'] ** (length - 1)
        if not math.isclose(episode['episode_return'], reward, abs_tol=1e-10, rel_tol=0):
            raise ValueError('Episode reward does not match task reward accounting.')
        if not math.isclose(episode['discounted_return'], discounted, abs_tol=1e-10, rel_tol=0):
            raise ValueError('Discounted reward does not match task reward accounting.')
    summary = summarize_episodes(episodes)
    for name, expected in summary.items():
        value = report['summary'][name]
        if expected is None:
            if value is not None:raise ValueError('Success-only length should be null.')
        elif not math.isclose(value, expected, abs_tol=1e-10, rel_tol=0):
            raise ValueError(f'Monitoring summary disagrees with raw episodes: {name}')
    return summary


def aggregate_metrics(rows, source):
    result={}
    names=('goal_arrival_rate','negative_terminal_rate','timeout_rate','mean_episode_return',
           'mean_discounted_return','mean_episode_steps_all_outcomes',
           'mean_steps_successful_episodes','mean_blocked_moves_per_episode')
    for family in ('dqn','tabular'):
        chosen=[r for r in rows if r['family']==family]
        if not chosen:
            continue
        result[family]={}
        for name in names:
            values=[r[source]['summary'][name] for r in chosen]
            count=sum(v is not None for v in values)
            result[family][name]={
                'mean':float(np.mean(values)) if count==len(values) else None,
                'sample_sd':float(np.std(values,ddof=1)) if count==len(values) and count>1 else None,
                'defined_seeds':count,'total_seeds':len(values),
            }
    return result


def audit_study(root, *, checkpoint_device='cpu', require_committed=False):
    root = Path(root).resolve()
    info = validate_plan(root, require_committed=require_committed)
    path = root/'results/seed-study'/info['plan_file_sha256'][:16]/'index.json'
    index = json.loads(path.read_text())
    if (index['status'] != 'completed' or index['plan_file_sha256'] != info['plan_file_sha256']
            or index['final_assessment_performed'] is not False):
        raise ValueError('Training study is not complete and frozen.')
    if [e['key'] for e in index['completed_runs']] != [j['key'] for j in info['jobs']]:
        raise ValueError('Study run identities/order differ from the plan.')
    for entry in index['prior_evidence'].values():
        for name, expected in entry['artifact_sha256'].items():
            if digest(root/entry['run_path']/name) != expected:
                raise ValueError('Prior evidence changed.')
    spec = GridSpec()
    model = build_model(spec)
    planned = value_iteration(model)
    reference = evaluate_model_policy(model, np.array(planned['greedy_actions']))
    ref_value = reference['stationary_discounted_value_from_start']
    env = GridWorld(spec)
    rows=[]
    for job,entry in zip(info['jobs'],index['completed_runs']):
        if matching_run(root,job,info['plan']) != entry:
            raise ValueError(f'Indexed run or artifacts changed: {job["key"]}')
        folder=root/entry['run_path']
        run=json.loads((folder/'run.json').read_text())
        cfg=json.loads((folder/'config.json').read_text())
        evaluations=json.loads((folder/'monitoring-evaluations.json').read_text())
        if [r['training_step'] for r in evaluations] != list(range(1000,40001,1000)):
            raise ValueError('Monitoring cadence differs.')
        for evaluation in evaluations:verify_episode_report(evaluation['evaluation'],cfg)
        selected=max(evaluations,key=lambda r:r['evaluation']['summary']['mean_discounted_return'])
        if selected['training_step'] != run['selected_training_step']:
            raise ValueError('Best-checkpoint selection or earliest tie is incorrect.')
        family=entry['family']
        if family=='dqn':
            agent,metadata=DQNAgent.load_checkpoint(folder/'best.pt',device=checkpoint_device)
            values=np.stack([agent.q_values(env.observation(pos)) for pos in model.states])
            expected_updates=run['selected_training_step']-cfg['warmup_steps']
            if sum(p.numel() for p in agent.q.parameters()) != 5252:
                raise ValueError('DQN architecture differs.')
        else:
            agent,metadata=TabularAgent.load_checkpoint(folder/'best.npz')
            values=np.stack([agent.q[env.observation(pos).argmax()] for pos in model.states])
            expected_updates=run['selected_training_step']
            if agent.alpha != cfg['alpha']:
                raise ValueError('Tabular update rate differs.')
        if (metadata['training_step'] != run['selected_training_step'] or metadata['mode'] != 'full'
                or metadata['config_sha256'] != run['config_sha256']
                or json_digest(metadata['training_config']) != run['config_sha256']
                or agent.updates != expected_updates or agent.gamma != cfg['gamma']):
            raise ValueError('Checkpoint metadata or update count disagrees.')
        stored=json.loads((folder/'best-policy.json').read_text())
        if [tuple(s['position']) for s in stored] != list(model.states):
            raise ValueError('Saved policy does not cover the nine states in order.')
        saved_values=np.array([s['action_values'] for s in stored])
        np.testing.assert_allclose(values,saved_values,rtol=1e-5,atol=1e-6)
        actions=values.argmax(axis=1)
        np.testing.assert_array_equal(actions,[s['greedy_action'] for s in stored])
        monitoring=evaluate_policy(policy_callback(model,actions),spec=spec,
            scenario_seeds=range(100000,100030),max_steps=200,gamma=.99)
        if normalized(monitoring) != selected['evaluation']:
            raise ValueError('Restored selected policy does not reproduce monitoring episodes.')
        best_report=json.loads((folder/'best-monitoring-evaluation.json').read_text())
        metrics=json.loads((folder/'metrics.json').read_text())
        if best_report != normalized(monitoring) or metrics['summary'] != monitoring['summary']:
            raise ValueError('Saved best monitoring metrics disagree.')
        history_name='loss.csv' if family=='dqn' else 'updates.csv'
        with (folder/history_name).open() as f:history=list(csv.DictReader(f))
        first_step=201 if family=='dqn' else 1
        if [int(r['step']) for r in history] != list(range(first_step,40001)):
            raise ValueError('Update history is incomplete or out of order.')
        for r in history:
            if not all(math.isfinite(float(v)) for v in r.values()):
                raise ValueError('Non-finite training history.')
            expected_epsilon=cfg['eps_start']+min(int(r['step'])/cfg['eps_decay_steps'],1.)*(cfg['eps_end']-cfg['eps_start'])
            if not math.isclose(float(r['epsilon']),expected_epsilon,abs_tol=1e-12,rel_tol=0):
                raise ValueError('Exploration schedule differs.')
        previous=0
        with (folder/'training-episodes.csv').open() as f:
            for ep in csv.DictReader(f):
                length,end=int(ep['steps']),int(ep['end_step'])
                if end-previous != length or not 1 <= length <= 200:
                    raise ValueError('Training episode transition accounting differs.')
                terminal=ep['outcome'] in ('goal','negative_terminal')
                if not terminal and (ep['outcome']!='timeout' or length!=200):
                    raise ValueError('Invalid training episode outcome.')
                reward=(1. if ep['outcome']=='goal' else -1. if terminal else 0.)-.04*(length-int(terminal))
                if not math.isclose(float(ep['episode_return']),reward,abs_tol=1e-9,rel_tol=0):
                    raise ValueError('Training return accounting differs.')
                previous=end
        if previous+run['unfinished_training_episode_steps']!=40000:
            raise ValueError('Training budget does not match completed/unfinished episodes.')
        exact=evaluate_model_policy(model,actions)
        raw_gap=ref_value-exact['stationary_discounted_value_from_start']
        if raw_gap < -max(1e-10,planned['value_error_bound_from_residual']):
            raise ValueError('Policy exceeds the planning reference beyond numerical tolerance.')
        rows.append({
            'key':job['key'],'family':family,'seed':job['seed'],'run_path':entry['run_path'],
            'training_source_commit':run['git_commit'],'selected_training_step':run['selected_training_step'],
            'checkpoint_file':'best.pt' if family=='dqn' else 'best.npz',
            'checkpoint_sha256':entry['artifact_sha256']['best.pt' if family=='dqn' else 'best.npz'],
            'states':[list(p) for p in model.states],'actions':actions.tolist(),
            'checkpoint_extraction_device':checkpoint_device if family=='dqn' else 'cpu',
            'max_abs_action_value_difference_from_saved_export':float(np.max(np.abs(values-saved_values))),
            'minimum_greedy_action_value_margin':float(np.min(np.sort(values,axis=1)[:,-1]-np.sort(values,axis=1)[:,-2])),
            'monitoring_summary':monitoring['summary'],'exact_model':exact,
            'stationary_value_gap_raw':float(raw_gap),
            'stationary_value_gap_display':float(max(0.,raw_gap)),
            'gap_display_rule':'clip tiny negative numerical roundoff to zero; raw value retained',
            'training_elapsed_seconds':run['elapsed_seconds'],
        })
    aggregates=aggregate_metrics(rows,'exact_model')
    return {'schema_version':1,'scope':'training audit and exact known-model policy expectations',
            'plan_sha256':info['plan_file_sha256'],'registered_commit':index['plan_frozen_commit'],
            'study_index':path.relative_to(root).as_posix(),'study_index_sha256':digest(path),
            'runs_verified':10,'monitoring_episodes_checked':12000,
            'reserved_final_assessment_performed':False,'exact_model_expectations_calculated':True,
            'reference_policy':planned,'reference_exact_model':reference,
            'runs':rows,'exact_model_aggregates':aggregates}

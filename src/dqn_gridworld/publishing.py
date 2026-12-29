"""Verify and summarize saved study evidence. Never simulates an episode."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .study import validate_plan,matching_run,digest
from .study_audit import aggregate_metrics,verify_episode_report
from .records import json_digest,write_json


def verify_results(root):
    root=Path(root).resolve()
    info=validate_plan(root,require_committed=False)
    training_path=root/'results/seed-study'/info['plan_file_sha256'][:16]/'index.json'
    training=json.loads(training_path.read_text())
    folder=root/'results/final-assessment'/info['plan_file_sha256'][:16]
    ledger=json.loads((folder/'assessment-index.json').read_text())
    identity=ledger['input_identity']
    if (ledger['status']!='completed' or ledger['reserved_final_assessment_performed'] is not True
            or ledger['input_fingerprint']!=json_digest(identity)
            or identity['plan_sha256']!=info['plan_file_sha256']
            or digest(training_path)!=identity['training_index_sha256']):
        raise ValueError('Final assessment identity differs from the registered study.')
    if len(ledger['models'])!=10 or len(training['completed_runs'])!=10:
        raise ValueError('Expected all ten selected policies.')
    for path,sha in identity['evaluation_files_sha256'].items():
        if digest(root/path)!=sha:raise ValueError(f'Assessment source/protocol changed: {path}')
    rows=[]
    for job,entry,assessment in zip(info['jobs'],training['completed_runs'],ledger['models']):
        if job['key']!=entry['key'] or job['key']!=assessment['key']:
            raise ValueError('Policy order/identity differs.')
        if matching_run(root,job,info['plan'])!=entry:
            raise ValueError('Training artifacts changed.')
        report_path=folder/assessment['file']
        if digest(report_path)!=assessment['sha256']:raise ValueError('Assessment report changed.')
        report=json.loads(report_path.read_text())
        checkpoint='best.pt' if job['family']=='dqn' else 'best.npz'
        if (report['input_fingerprint']!=ledger['input_fingerprint']
                or report['checkpoint_sha256']!=entry['artifact_sha256'][checkpoint]
                or report['checkpoint_sha256']!=identity['selected_checkpoints'][job['key']]
                or report['assessment_role']!='reserved_final_selected_policy'):
            raise ValueError('Selected-checkpoint identity differs.')
        cfg={'grid':job['resolved_config']['grid'],'evaluation_seed_start':900000,
             'eval_episodes':5000,'gamma':.99,'max_steps_per_episode':200}
        verify_episode_report(report['sampled_final'],cfg)
        policy=json.loads((root/entry['run_path']/'best-policy.json').read_text())
        if report['states']!=[p['position'] for p in policy] or report['actions']!=[p['greedy_action'] for p in policy]:
            raise ValueError('Final policy differs from frozen checkpoint export.')
        report['training_metadata']=json.loads((root/entry['run_path']/'run.json').read_text())
        report['sampled_outcome_counts']={outcome:sum(e['outcome']==outcome for e in report['sampled_final']['episodes'])
                                         for outcome in ('goal','negative_terminal','timeout')}
        rows.append(report)
    if digest(folder/'summary.json')!=ledger['summary_sha256']:
        raise ValueError('Final summary changed.')
    original_summary=json.loads((folder/'summary.json').read_text())
    sampled=aggregate_metrics(rows,'sampled_final');exact=aggregate_metrics(rows,'exact_model')
    for calculated,saved in ((sampled,original_summary['sampled_final_aggregates']),
                             (exact,original_summary['exact_model_aggregates'])):
        for family,metrics in calculated.items():
            for metric,statistics in metrics.items():
                for name,value in statistics.items():
                    expected=saved[family][metric][name]
                    if value is None:
                        if expected is not None:raise ValueError('Undefined aggregate differs.')
                    elif not math.isclose(value,expected,abs_tol=1e-12,rel_tol=0):
                        raise ValueError('Final aggregate metrics disagree with per-policy results.')
    reference_path=root/info['plan']['prior_evidence']['model_reference']
    references=json.loads((reference_path/'reference-metrics.json').read_text())
    return {'root':root,'plan':info['plan'],'plan_sha256':info['plan_file_sha256'],
            'training_index':training,'assessment_ledger':ledger,'rows':rows,
            'sampled':sampled,'exact':exact,'references':references}


def write_reports(root):
    data=verify_results(root);root=data['root'];docs=root/'docs';docs.mkdir(exist_ok=True)
    serial={'version':'0.1.0','plan_sha256':data['plan_sha256'],
            'training_source_commit':data['training_index']['plan_frozen_commit'],
            'assessment_input_fingerprint':data['assessment_ledger']['input_fingerprint'],
            'episodes_per_policy':5000,'selected_policies':10,'policy_episode_evaluations':50000,
            'distinct_movement_seed_ids':5000,'sampled_final_aggregates':data['sampled'],
            'exact_model_aggregates':data['exact'],'known_model_references':data['references'],
            'per_seed':[{
                'family':r['family'],'seed':r['seed'],'run_path':r['run_path'],
                'selected_training_step':r['selected_training_step'],
                'sampled_outcome_counts':r['sampled_outcome_counts'],
                'sampled_final_summary':r['sampled_final']['summary'],
                'exact_model_summary':r['exact_model']['summary'],
                'stationary_value_gap_raw':r['stationary_value_gap_raw'],
                'training_elapsed_seconds':r['training_metadata']['elapsed_seconds'],
            } for r in data['rows']],
            'variation':'mean and sample standard deviation over five training seeds; not confidence intervals',
            'assessment_complete':True}
    write_json(docs/'final-results-summary.json',serial)
    metric_names=list(data['sampled']['dqn'])
    with (docs/'final-results-per-seed.csv').open('w',newline='',encoding='utf-8') as output:
        names=['family','seed','selected_training_step',*metric_names,'goal_episodes','negative_terminal_episodes','timeout_episodes','stationary_value_gap_raw']
        writer=csv.DictWriter(output,fieldnames=names,lineterminator='\n');writer.writeheader()
        for r in data['rows']:
            writer.writerow({'family':r['family'],'seed':r['seed'],'selected_training_step':r['selected_training_step'],
                **{k:r['sampled_final']['summary'][k] for k in metric_names},
                **{k+'_episodes':r['sampled_outcome_counts'][k] for k in ('goal','negative_terminal','timeout')},
                'stationary_value_gap_raw':r['stationary_value_gap_raw']})
    lines=['# Verified final navigation results','',
           'Each selected policy was assessed on 5,000 reserved movement seeds, 900000 through 904999, under the original stochastic grid and 200-step cap. All ten predeclared policies were retained.','',
           '| Measure | DQN: mean ± sample SD | Tabular: mean ± sample SD |',
           '|---|---:|---:|']
    labels={'goal_arrival_rate':'Goal arrivals (%)','negative_terminal_rate':'Negative-terminal arrivals (%)',
            'timeout_rate':'Timeouts (%)','mean_episode_return':'Collected reward per episode',
            'mean_discounted_return':'Discounted reward per episode',
            'mean_episode_steps_all_outcomes':'Attempted moves per episode, all outcomes',
            'mean_steps_successful_episodes':'Attempted moves on successful episodes',
            'mean_blocked_moves_per_episode':'Blocked moves per episode'}
    for key,label in labels.items():
        factor=100 if key.endswith('_rate') else 1
        cells=[]
        for family in ('dqn','tabular'):
            stats=data['sampled'][family][key]
            cells.append(f'{factor*stats["mean"]:.4f} ± {factor*stats["sample_sd"]:.4f}' if stats['mean'] is not None else 'undefined')
        lines.append(f'| {label} | '+ ' | '.join(cells)+' |')
    difference=100*(data['sampled']['dqn']['goal_arrival_rate']['mean']-data['sampled']['tabular']['goal_arrival_rate']['mean'])
    lines+=['',f'The observed mean goal-arrival difference is {difference:.3f} percentage points. It is a descriptive result on this fixed grid, not a claim of statistically established or general DQN superiority.','',
            '## What the numbers mean','',
            '- Goal arrivals count episodes ending at the +1 cell. A 97.79% rate means approximately 98 goal arrivals per 100 attempts in these scenarios. It does not measure action-label accuracy.',
            '- Negative-terminal arrivals are failures ending at the -1 cell. No timeouts were observed, but that does not prove timeouts impossible under every movement sequence.',
            '- Collected reward combines the terminal outcome with -0.04 costs on nonterminal moves. A reward of 0.7385 is not a 73.85% success rate.',
            '- Route lengths count attempted actions, including slips and blocked moves. Successful-route length conditions on success; all-outcome length keeps failures visible.',
            '- Discounted reward values earlier outcomes more strongly according to gamma 0.99. It is the checkpoint selection objective, distinct from success probability alone.','',
            '## Evidence types and limitations','',
            'Sample standard deviations describe variation among five trained policies. They are not confidence intervals. Movement seed IDs are shared across policies, so the 50,000 policy-episode evaluations are not 50,000 independent task/scenario draws. Identical policies produce identical outcomes on the same movement seeds.','',
            'Known-model expected goal arrivals are 97.58% for the five DQN policies and 97.20% for the five tabular policies on average. These are calculations from the transition model, not the sampled final rates above. The uniform-random and planning references are also model-derived expectations, not learned-model test results.','',
            'The 30 reused monitoring episodes produced 100% goal arrivals for every selected checkpoint; the reserved assessment exposed nonzero failure rates. Keep the registered selections unchanged.','',
            'Equal 40,000-transition budgets do not imply equal computation: DQN used 39,800 replay updates on CUDA, while tabular learning used 40,000 direct updates on CPU. Architecture, precision and optimization also differ.','',
            'Historical coursework has no supplied raw numerical logs or trained checkpoint. No original-versus-revised percentage improvement is claimed. Results cover one small fixed grid and start state, not unseen layouts or robot hardware.']
    (docs/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Verified ten policies and 50,000 saved episode records; no simulation performed.')
    print('Wrote docs/FINAL_RESULTS.md, final-results-summary.json and final-results-per-seed.csv.')
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.verify_only:
        verify_results(args.root)
        print('Verified ten selected policies, their artifact identities, and 50,000 saved final episodes. No simulation performed.')
    else:
        write_reports(args.root)


if __name__=='__main__':
    main()

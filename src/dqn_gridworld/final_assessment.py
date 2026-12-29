"""Once-only reserved assessment of the ten frozen selected policies."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from .planning import build_model, policy_callback
from .environment import GridSpec
from .evaluation import evaluate_policy
from .records import json_digest, write_json
from .study import validate_plan, verify_runtime, digest, _git
from .study_audit import audit_study, aggregate_metrics, verify_episode_report

EVALUATION_FILES=(
    'src/dqn_gridworld/study_audit.py','src/dqn_gridworld/final_assessment.py',
    'scripts/audit_completed_study.py','scripts/run_final_assessment.py',
    'docs/FINAL_ASSESSMENT_PROTOCOL.md',
)


def assess_selected_policy(row, model, settings, fingerprint):
    """Pure policy assessment helper; the entry point supplies frozen seed IDs.

    Unit tests call this helper only with small diagnostic fixture seed sets.
    """
    if row['states'] != [list(p) for p in model.states]:
        raise ValueError('Lookup table state order differs from the task.')
    callback=policy_callback(model,np.asarray(row['actions']))
    sampled=evaluate_policy(callback,spec=model.spec,
        scenario_seeds=range(settings['seed_start'],settings['seed_start']+settings['episodes']),
        max_steps=settings['max_steps'],gamma=settings['gamma'])
    return {**row,'schema_version':1,'input_fingerprint':fingerprint,
            'assessment_role':'reserved_final_selected_policy',
            'simulation_method':'fresh stochastic episodes using checkpoint-verified stationary actions',
            'sampled_final':sampled,'reserved_final_assessment_performed':True}


def validate_assessment_report(report,row,settings,fingerprint,model):
    if (report.get('input_fingerprint')!=fingerprint or report.get('key')!=row['key']
            or report.get('checkpoint_sha256')!=row['checkpoint_sha256']
            or report.get('actions')!=row['actions'] or report.get('states')!=row['states']
            or report.get('assessment_role')!='reserved_final_selected_policy'
            or report.get('reserved_final_assessment_performed') is not True):
        raise ValueError('Saved assessment identity differs from frozen inputs.')
    cfg={'grid':model.spec.to_dict(),'evaluation_seed_start':settings['seed_start'],
         'eval_episodes':settings['episodes'],'gamma':settings['gamma'],
         'max_steps_per_episode':settings['max_steps']}
    verify_episode_report(report['sampled_final'],cfg)


def process_assessments(destination,rows,settings,identity,model):
    """Persist fixed assessments; reuse completed reports without resimulation."""
    if identity.get('assessment_settings')!=settings or identity.get('selected_checkpoints')!={r['key']:r['checkpoint_sha256'] for r in rows}:
        raise ValueError('Assessment identity does not bind the supplied settings and checkpoints.')
    destination=Path(destination)
    ledger_path=destination/'assessment-index.json'
    fingerprint=json_digest(identity)
    if destination.exists() and not ledger_path.is_file():
        raise RuntimeError('Assessment folder exists without a ledger; preserve it and inspect before proceeding.')
    if ledger_path.exists():
        ledger=json.loads(ledger_path.read_text())
        if ledger['input_fingerprint']!=fingerprint or ledger['input_identity']!=identity:
            raise RuntimeError('Frozen assessment inputs changed; do not restart with different inputs.')
    else:
        destination.mkdir(parents=True,exist_ok=False)
        ledger={'schema_version':1,'status':'running','input_fingerprint':fingerprint,
                'input_identity':identity,'started_utc':datetime.now(timezone.utc).isoformat(),
                'models':[],'interruptions':[],'reserved_final_assessment_performed':False}
        write_json(ledger_path,ledger)
    entries={e['key']:e for e in ledger['models']}
    expected_keys=[r['key'] for r in rows]
    if not set(entries)<=set(expected_keys):
        raise RuntimeError('Ledger contains an unplanned policy.')
    reports={}
    for row in rows:
        entry=entries.get(row['key'])
        path=destination/(row['key']+'.json')
        if entry:
            if entry['file']!=path.name or not path.is_file() or digest(path)!=entry['sha256']:
                raise RuntimeError('A completed assessment report changed or disappeared.')
            report=json.loads(path.read_text())
            validate_assessment_report(report,row,settings,fingerprint,model)
            reports[row['key']]=report
        elif path.exists():
            raise RuntimeError('An unindexed assessment file exists; inspect it without overwriting or rerunning.')
    if ledger['status']=='completed':
        if len(reports)!=len(rows) or digest(destination/'summary.json')!=ledger['summary_sha256']:
            raise RuntimeError('Completed assessment evidence is inconsistent.')
        print('Reserved assessment already completed and verified; no scenarios were rerun.',flush=True)
        return ledger_path
    ledger['status']='running'
    write_json(ledger_path,ledger)
    try:
        for row in rows:
            if row['key'] not in reports:
                print(f'Assessing {row["key"]}: {settings["episodes"]} reserved episodes',flush=True)
                report=assess_selected_policy(row,model,settings,fingerprint)
                validate_assessment_report(report,row,settings,fingerprint,model)
                path=destination/(row['key']+'.json')
                write_json(path,report)
                reports[row['key']]=report
                entries[row['key']]={'key':row['key'],'file':path.name,'sha256':digest(path),
                                     'checkpoint_sha256':row['checkpoint_sha256']}
                ledger['models']=[entries[k] for k in expected_keys if k in entries]
                write_json(ledger_path,ledger)
            summary=reports[row['key']]['sampled_final']['summary']
            print(f'{row["key"]}: goal arrivals {summary["goal_arrival_rate"]:.2%}; '
                  f'negative terminal {summary["negative_terminal_rate"]:.2%}; '
                  f'timeouts {summary["timeout_rate"]:.2%}; '
                  f'mean successful route {summary["mean_steps_successful_episodes"]} steps',flush=True)
        ordered=[reports[k] for k in expected_keys]
        summary={'schema_version':1,'input_fingerprint':fingerprint,
                 'assessment_role':'reserved_final_selected_policy',
                 'reserved_final_assessment_performed':True,
                 'selected_policy_count':len(rows),'episodes_per_policy':settings['episodes'],
                 'movement_seeds_shared_across_policies':True,
                 'sampled_final_aggregates':aggregate_metrics(ordered,'sampled_final'),
                 'exact_model_aggregates':aggregate_metrics(ordered,'exact_model'),
                 'variation_definition':'sample standard deviation across training seeds; not a confidence interval',
                 'models':[{'key':r['key'],'family':r['family'],'seed':r['seed'],
                            'sampled_final_summary':r['sampled_final']['summary'],
                            'exact_model_summary':r['exact_model']['summary'],
                            'stationary_value_gap_raw':r['stationary_value_gap_raw']} for r in ordered]}
        write_json(destination/'summary.json',summary)
        ledger.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),
                      summary_sha256=digest(destination/'summary.json'),
                      reserved_final_assessment_performed=True)
        write_json(ledger_path,ledger)
        print('Reserved final assessment completed for all frozen selected policies.',flush=True)
        print(f'Assessment index: {ledger_path}',flush=True)
        return ledger_path
    except BaseException as error:
        ledger['status']='stopped'
        ledger['interruptions'].append({'utc':datetime.now(timezone.utc).isoformat(),
                                        'type':type(error).__name__,'message':str(error)})
        write_json(ledger_path,ledger)
        raise


def require_committed_evidence(root,audit):
    index=json.loads((root/audit['study_index']).read_text())
    names=set(EVALUATION_FILES)
    names.add(audit['study_index'])
    names.update(('docs/TRAINING_STUDY_AUDIT.json','docs/TRAINING_STUDY_AUDIT.md'))
    for entry in [*index['completed_runs'],*index['prior_evidence'].values()]:
        names.update(f'{entry["run_path"]}/{name}' for name in entry['artifact_sha256'])
    tracked=set(_git(root,'ls-tree','-r','--name-only','HEAD').decode().splitlines())
    missing=names-tracked
    if missing:
        raise RuntimeError('Commit frozen training evidence and assessment tools first: '+', '.join(sorted(missing)))
    changed=_git(root,'diff','--name-only','HEAD','--',*sorted(names)).decode().strip()
    if changed:
        raise RuntimeError('Assessment evidence/tools differ from their commit: '+changed)


def run_final_assessment(root,*,dry_run=False):
    root=Path(root).resolve()
    info=validate_plan(root,require_committed=True)
    if not dry_run:
        verify_runtime(info['plan'])
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    audit=audit_study(root,checkpoint_device='cpu' if dry_run else 'cuda',require_committed=True)
    settings={**{k:v for k,v in info['plan']['reserved_final_assessment'].items() if k!='status'},
              'gamma':info['plan']['monitoring']['gamma']}
    if dry_run:
        print(f'Verified {audit["runs_verified"]} frozen selected checkpoints and their monitoring records.')
        for row in audit['runs']:
            print(f'{row["key"]}: {settings["episodes"]} episodes, movement seeds '
                  f'{settings["seed_start"]} through {settings["seed_start"]+settings["episodes"]-1}')
        print('Dry run only: reserved scenarios were not simulated. Actual execution also requires committed tools and trained artifacts.')
        return None
    require_committed_evidence(root,audit)
    identity={'plan_sha256':audit['plan_sha256'],'registered_commit':audit['registered_commit'],
              'training_index_sha256':audit['study_index_sha256'],
              'assessment_settings':settings,'evaluation_files_sha256':{p:digest(root/p) for p in EVALUATION_FILES},
              'selected_checkpoints':{r['key']:r['checkpoint_sha256'] for r in audit['runs']}}
    destination=root/'results/final-assessment'/audit['plan_sha256'][:16]
    return process_assessments(destination,audit['runs'],settings,identity,build_model(GridSpec()))

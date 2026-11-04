"""Editorial preservation, deterministic source checks and PDF geometry checks."""
from pathlib import Path
import csv, hashlib, json, re
import pypdfium2 as pdfium
from check_exact_values import check_values

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def validate():
    original=ROOT.parent/'adaptive_hutchpp_20261022_v3_research_report'
    protected=json.loads((ROOT/'provenance/v3_source_sha256.json').read_text())
    if original.exists():
        assert all((original/k).exists() and sha(original/k)==v
                   for k,v in protected.items()),'Prior edition changed'
    preserved={}
    for directory in ['sections','figures','figure_sources','evidence']:
        names=[k for k in protected if k.startswith(directory+'/')]
        assert all((ROOT/k).exists() and sha(ROOT/k)==protected[k] for k in names)
        preserved[directory]=len(names)
    assert sha(ROOT/'STATEMENT_LEAN_FIDELITY.csv')==sha(
        ROOT/'provenance/v3_records/STATEMENT_LEAN_FIDELITY.csv')
    old=read_csv(ROOT/'provenance/v3_records/CLAIM_TO_SOURCE.csv')
    current=read_csv(ROOT/'CLAIM_TO_SOURCE.csv')
    by_id={r['claim_id']:r for r in current}
    for r in old:
        for field in ['claim','source','source_locator','scope','notation_reference']:
            assert by_id[r['claim_id']][field]==r[field],(r['claim_id'],field)
    assert len(old)==49 and len(current)==50
    cross=json.loads((ROOT/'supplement_sections/SUPPLEMENT_RESULT_CROSSWALK.json').read_text())
    assert len(cross['legacy_results'])==17
    assert len(cross['delta_and_negative_u_results'])==10
    for r in cross['legacy_results']+cross['delta_and_negative_u_results']:
        assert r['statement_whitespace_normalized_equal']
        assert r['proof_whitespace_normalized_equal']
    compiled={}
    for stem in ['main','supplement']:
        log=(ROOT/f'{stem}.log').read_text(errors='replace')
        assert not re.search(r'Overfull|undefined|multiply defined|LaTeX Warning:',log)
        labels=re.findall(r'\\newlabel\{([^}]+)\}',(ROOT/f'{stem}.aux').read_text())
        assert len(labels)==len(set(labels))
        doc=pdfium.PdfDocument(ROOT/f'{stem}.pdf')
        bounds=[]
        for page_index,page in enumerate(doc):
            width,height=page.get_size()
            textpage=page.get_textpage()
            for char_index in range(textpage.count_chars()):
                l,b,r,t=textpage.get_charbox(char_index)
                if l<-.5 or b<-.5 or r>width+.5 or t>height+.5:
                    bounds.append((page_index+1,char_index,[l,b,r,t]))
        assert not bounds,(stem,bounds[:5])
        compiled[stem]={'pages':len(doc),'pdf_sha256':sha(ROOT/f'{stem}.pdf'),
                        'unique_labels':len(labels),'off_page_characters':len(bounds)}
    assert compiled['main']['pages']<=25
    assert compiled['supplement']['pages']==cross['pdf_pages']
    assert compiled['supplement']['pdf_sha256']==cross['pdf_sha256']
    ev=ROOT/'evidence'
    heldout=next(r for r in read_csv(ev/'allocation_v1/policy_heldout_summary.csv')
                 if r['stratum']=='ALL' and r['method']=='offline_tuned_group_holdout')
    assert abs(float(heldout['saving_vs_standard_pct'])-19.7927465)<.000001
    c1=next(r for r in read_csv(ev/'checking_24pct_baseline_20261020_v1/run_verified/method_summary.csv')
            if r['rank_scope']=='all' and r['method']=='checked24')
    assert abs(float(c1['equal_rank_ratio_of_means'])-84/66)<1e-10
    c2=next(r for r in read_csv(ev/'checking_repayment_20261021_v1/tables/cohort_comparison.csv')
            if r['cohort']=='main' and r['method']=='observable_checking')
    assert abs(float(c2['ratio_conditional_risk_offline'])-1.459522)<.000001
    c4=read_csv(ev/'checking_repairability_20261021_v1/BREAK_EVEN.csv')
    assert [int(r['maximum_integer_checks_with_ideal_headroom']) for r in c4]==[1,2,4,4]
    fresh=ev/'fixed_allocation_fresh_validation_20261022_v1'
    metadata=json.loads((fresh/'SOURCE_METADATA.json').read_text())
    assert all(sha(fresh/r['copy'])==r['sha256'] for r in metadata['files'])
    row=next(r for r in read_csv(fresh/'comparisons.csv')
             if r['group_type']=='all' and r['policy_a']=='17pct' and r['policy_b']=='24pct')
    assert float(row['ratio_bootstrap95_low'])<1<float(row['ratio_bootstrap95_high'])
    config=json.loads((fresh/'config.json').read_text())
    assert config['paths_per_matrix']==128
    assert len(config['cases'])==96 and len(config['budgets'])==4
    return {'status':'PASS','prior_edition_protected_files':len(protected),
            'preserved_new_tree_files':preserved,'legacy_results':17,
            'delta_and_negative_u_statement_proof_pairs':10,
            'unchanged_core_display_blocks':cross['unchanged_copied_module_display_blocks'],
            'historical_claims_preserved':49,'current_claim_rows':50,
            'formal_interface_rows':len(read_csv(ROOT/'STATEMENT_LEAN_FIDELITY.csv')),
            'compiled':compiled,'exact_values':check_values(),
            'empirical_checks':'Existing source tables only; no new draws, experiments or bootstrap',
            'formal_status':'Existing historical audit preserved; no new Lean build',
            'visual_status':'Separate page-by-page review record; not inferred from compilation'}

if __name__=='__main__':
    result=validate()
    (ROOT/'validation/EDITORIAL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','compiled','legacy_results',
                       'current_claim_rows','formal_interface_rows']},indent=2))

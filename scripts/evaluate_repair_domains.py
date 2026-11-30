"""Score selected repairs over bounded input domains with independent Python oracles."""
import argparse
import json
from pathlib import Path
from benchmark_repair_pilot import TASKS
from compare_repair_feedback import check
from benchmark_local_coder import extract

# Domain bounds are inclusive. Restrict decimal-digit tasks to their intended widths.
SIGNED = (-100,100)
NAT = (0,200)
BYTE = (0,255)
ORACLES = {
    "absolute":(SIGNED,abs),"negative_part":(SIGNED,lambda x:max(0,-x)),
    "positive_part":(SIGNED,lambda x:max(0,x)), "sign":(SIGNED,lambda x:(x>0)-(x<0)),
    "is_even":(SIGNED,lambda x:x%2==0),"is_odd":(SIGNED,lambda x:x%2!=0),
    "ceil_half":(NAT,lambda x:-(-x//2)), "floor_half":(NAT,lambda x:x//2),
    "round_tens":(NAT,lambda x:10*((x+5)//10)), "ceil_tens":(NAT,lambda x:-(-x//10)),
    "last_digit":(NAT,lambda x:int(str(x)[-1])),
    "tens_digit":(NAT,lambda x:int(str(x).zfill(2)[-2])),
    "digit_sum_two":((0,99),lambda x:sum(map(int,str(x)))),
    "reverse_two":((0,99),lambda x:int(str(x).zfill(2)[::-1])),
    "seconds_part":((0,600),lambda x:divmod(x,60)[1]),
    "minutes_part":((0,600),lambda x:divmod(x,60)[0]),
    "clamp_percent":((-100,200),lambda x:min(100,max(0,x))),
    "within_week":((-2,10),lambda x:x in range(1,8)),
    "weekend":((1,7),lambda x:x in (6,7)),
    "next_weekday":((1,7),lambda x:[2,3,4,5,6,7,1][x-1]),
    "previous_weekday":((1,7),lambda x:[7,1,2,3,4,5,6][x-1]),
    "is_digit_ascii":(BYTE,lambda x:48<=x<=57),
    "lower_ascii":(BYTE,lambda x:ord(chr(x).lower()) if 65<=x<=90 else x),
    "upper_ascii":(BYTE,lambda x:ord(chr(x).upper()) if 97<=x<=122 else x),
    "is_space_tab":(BYTE,lambda x:x in (9,32)),
    "square":(SIGNED,lambda x:x**2),"cube":(SIGNED,lambda x:x**3),
    "triangle":(NAT,lambda x:sum(range(x+1))),
    "low_nibble":(BYTE,lambda x:x%16),"high_nibble":(BYTE,lambda x:x//16)
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    rows=[json.loads(line) for line in args.trials.read_text().splitlines()]
    assert len({(r["task"],r["arm"]) for r in rows})==len(rows)==120
    compiled={}
    results=[]
    for name,_,reference,visible,reserved in TASKS:
        (low,high),oracle=ORACLES[name]
        examples=[(x,int(oracle(x))) for x in range(low,high+1)]
        assert all(int(oracle(x))==y for x,y in [visible,*reserved])
        assert check(f"int solve(int x) {{ return {reference}; }}",examples)["passed"], name
        for row in (r for r in rows if r["task"]==name):
            source=row["selected"]
            passed=False
            if source:
                if extract(source)!=source:
                    raise ValueError("Candidate failed expression validation")
                key=(name,source)
                if key not in compiled:
                    compiled[key]=check(source,examples)["passed"]
                passed=compiled[key]
            results.append(dict(task=name,arm=row["arm"],domain=[low,high],domain_pass=passed,
                                reserved_pass=row["solved"]))
    args.output.write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()

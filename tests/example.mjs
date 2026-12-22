/* Check all input settings in the offline page. Requires Node 18+ and Python. */
import {readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const html=readFileSync(new URL('../example/index.html',import.meta.url),'utf8');
const code=html.split('<script id="formula">')[1].split('</script>')[0];
const {rates, guaranteed, fraction}=vm.runInNewContext(code+'\n;({rates, guaranteed, fraction})');
const raw=execFileSync(process.env.PYTHON || 'python3',[fileURLToPath(new URL('binary.py',import.meta.url)), '--json'],{encoding:'utf8'});
const data=JSON.parse(raw.trim().split('\n').at(-1));
for (const [a,b,k,...ref] of data) {
    rates(a/100,b/100,k).slice(1).forEach((x,i)=>assert(Math.abs(x-ref[i])<1e-12));
}
let count=0;
for(let a=0;a<=100;a++) for(let b=0;b<=100;b++) {
    let prior=[0,0,0,0,0];
    for(let k=1;k<=16;k++){
        const values=rates(a/100,b/100,k);
        values.forEach((x,i)=>{
            assert(x>=-1e-12 && x<=1+1e-12);
            if(i>1) assert(x+1e-12>=values[i-1]);
            assert(x+1e-12>=prior[i]);
        });
        prior=values;
        count++;
    }
}
console.log(count,'settings in the two-label display,',data.length,'Python references passed');
count=0;
for(let k=1;k<=64;k++) {
    let last=fraction(k);
    assert(guaranteed(k,0)===0);
    for(let j=1;j<=100;j++) {
        const b=k*(j/100),g=guaranteed(k,b);
        assert(g<=b+1e-12 && g/b>=last-1e-12);
        last=g/b;
        count++;
    }
    assert(Math.abs(last-1)<1e-12);
}
console.log(count,'positive overlap settings in the guarantee display passed');

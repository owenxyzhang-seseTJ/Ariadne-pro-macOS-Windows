"""Portable launcher around the unmodified Ariadne Pro agent."""
import json
import sys
import platform
from pathlib import Path
import importlib.metadata as md
from importlib.util import find_spec

root=Path(__file__).resolve().parents[1]
def show(o):
    print(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False))
def config():
    return {'mcpServers':{'ariadne-pro':{'command':'/bin/sh','args':[str(root/'ariadne-pro'),'mcp']}}}
def doctor():
    if platform.machine()!='arm64' or sys.platform!='darwin' or sys.version_info[:2]!=(3,12) or sys.implementation.name!='cpython':
        raise SystemExit('此安装包需要 Apple Silicon macOS 和 arm64 CPython 3.12。')
    import ariadne,ariadne_xtal
    from ariadne.agent.engine import capabilities
    from ariadne_xtal.kernels import kernel_status
    data=capabilities()
    mods=[Path(m.__file__).resolve() for m in (ariadne,ariadne_xtal)]
    if any(not p.is_relative_to(root/'macos/source') for p in mods):
        raise SystemExit(f'加载了其他版本 {mods}')
    if data['build']!='0.8.0-resolution' or not {'resolve.screen','resolve.fit','resolve.select','resolve.audit'}<=data['actions'].keys():
        raise SystemExit('Ariadne Pro 版本或解析工具不匹配。')
    kernel=kernel_status('cpp')
    if not kernel['compiled_available'] or kernel['resolved']!='cpp':
        raise SystemExit('C++ 内核无法加载。请检查 CPython 3.12 和 arm64 动态库。')
    from ariadne.server import mcp
    return dict(build=data['build'],engine=data['native_structure_engine']['name'],backend=kernel['resolved'],
        python=sys.executable,python_version=platform.python_version(),modules=list(map(str,mods)),
        versions={name:md.version(name) for name in ['numpy','scipy','gemmi','mcp','threadpoolctl']},
        raw_modules={key:find_spec(key) is not None for key in ('dials','cctbx')},
        command=str(root/'ariadne-pro'),mcp_transport='stdio')
def demo(target):
    from ariadne.agent import engine
    from ariadne.agent.store import Store
    from contextlib import closing
    from shutil import copyfile
    target=target.resolve()
    target.mkdir(parents=True,exist_ok=False)
    example=root/'examples/cobalt'
    spec=json.loads((example/'request.json').read_text())
    session=target/'session'
    engine.initialize(spec,session,base=example)
    result=engine.run(session)
    nodes={n['id']:n['status'] for n in result['nodes']}
    info={'session':str(session),'nodes':nodes}
    if any(value!='succeeded' for value in nodes.values()) or 'select' not in nodes:
        show(info)
        raise SystemExit('检查 agent status 返回的具体节点错误。')
    with closing(Store(session)) as s:
        select=s.node('select')['result']
        info.update(selection=select['status'],audit=s.node('final-audit')['result']['status'])
        if select.get('model_eligible') and 'structure_cif' in select['preferred']:
            copyfile(session/select['preferred']['structure_cif']['path'],target/'native_candidate.cif')
            info['native_candidate']=str(target/'native_candidate.cif')
    sys.path.insert(0,str(root/"lib"))
    from review import apply
    for sample in ['cobalt','zinc-twin']:
        path=root/'examples'/sample
        outcome=apply(path/'case.json',path/'recorded.json',target/sample,'archived_proposal')
        info[sample]=outcome
    (target/'results.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    show(info)
if __name__=='__main__':
    if sys.argv[1]=='doctor':show(doctor())
    elif sys.argv[1]=='config':show(config())
    elif sys.argv[1]=='demo' and len(sys.argv)==3:
        try:demo(Path(sys.argv[2]))
        except FileExistsError as e:raise SystemExit(f'请指定新目录 {e.filename}')
    else:raise SystemExit('用法为 ariadne-pro demo <新目录>')

#!/bin/bash
# Re-runnable Railway -> relay 242 delta sync for mikeos-storyteller-cloud (2026-11-18). Run from latidude (needs
# `ssh mikeoslaptop` = space-computer with the railway-agent container, and root on 242 via ~/.ssh/mikeos_media).
#   ops/sync_from_railway.sh            fetch a fresh Railway dump, then upsert new rows (242 rows win)
#   ops/sync_from_railway.sh --update   same, but Railway's version overwrites rows that exist on both
#   DUMP=/data/mikeos-clouds/dumps/x.dump ops/sync_from_railway.sh   use a dump already on 242
# Railway access: read-only. A temporary SSH key is registered under a private HOME in railway-agent and
# removed again at the end. Nothing is printed except table counts.
set -euo pipefail
S=storyteller; PROJECT=mikeos-storyteller-cloud; SCHEMA=storyteller
R242="ssh -o BatchMode=yes -i $HOME/.ssh/mikeos_media root@91.98.177.242"
SPACE="ssh -o BatchMode=yes mikeoslaptop"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DUMP=${DUMP:-}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -z "$DUMP" ]; then
  DUMP=/data/mikeos-clouds/dumps/$S-railway-$STAMP.dump
  KEYNAME=sync-$S-$STAMP
  $SPACE "docker start railway-agent >/dev/null"
  # helper: railway CLI with the token from secretz (railway-agent's own key), private HOME, ssh wrapper
  $SPACE "docker exec -i railway-agent sh -c 'cat > /tmp/rsync-$S.py'" <<PY
import json,os,sys,subprocess,base64,urllib.request
H="/tmp/rh-sync-$S"
def tok():
    d=json.load(urllib.request.urlopen(urllib.request.Request('https://secretz-api.osmike.com/v1/secrets/RAILWAY_API_TOKEN',headers={'X-API-KEY':os.environ['A2A_AGENT_KEY']})))
    return d.get('value') or (d.get('secret') or {}).get('value')
def gql(t,q):
    r=urllib.request.Request("https://backboard.railway.com/graphql/v2",json.dumps({"query":q}).encode(),{"Authorization":"Bearer "+t,"Content-Type":"application/json","User-Agent":"Mozilla/5.0"})
    return json.load(urllib.request.urlopen(r))
t=tok(); os.makedirs(H+"/bin",exist_ok=True); os.makedirs(H+"/.ssh",exist_ok=True); os.chmod(H,0o700)
if not os.path.exists(H+"/.ssh/id_ed25519"):
    subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-C","$KEYNAME","-f",H+"/.ssh/id_ed25519"],check=True)
open(H+"/bin/ssh","w").write("#!/bin/sh\nexec /usr/bin/ssh -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=%s/.ssh/known_hosts -o IdentitiesOnly=yes -i %s/.ssh/id_ed25519 \"\$@\"\n"%(H,H)); os.chmod(H+"/bin/ssh",0o755)
env=dict(os.environ,RAILWAY_API_TOKEN=t,HOME=H,PATH=H+"/bin:"+os.environ["PATH"])
cli=["npx","-y","@railway/cli@latest"]
q=lambda a: subprocess.run(cli+a,env=env,cwd=H,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
if sys.argv[1]=="remove":
    q(["ssh","keys","remove","$KEYNAME"]); subprocess.run(["rm","-rf",H]); sys.exit(0)
p=[e["node"] for e in gql(t,"{ projects { edges { node { id name environments { edges { node { id } } } } } } }")["data"]["projects"]["edges"] if e["node"]["name"]=="$PROJECT"][0]
q(["ssh","keys","add","-k",H+"/.ssh/id_ed25519.pub","-n","$KEYNAME"])
cmd="pg_dump -U \"\$PGUSER\" -d \"\$PGDATABASE\" -Fc --no-owner --no-acl -n $SCHEMA | base64 -w0"
r=subprocess.run(cli+["ssh","-p",p["id"],"-e",p["environments"]["edges"][0]["node"]["id"],"-s","Postgres","--","sh","-c",cmd],env=env,cwd=H,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
sys.stdout.buffer.write(base64.b64decode(r.stdout))
PY
  trap '$SPACE "docker exec railway-agent python3 /tmp/rsync-$S.py remove; docker exec railway-agent rm -f /tmp/rsync-$S.py" || true' EXIT
  $SPACE "docker exec railway-agent python3 /tmp/rsync-$S.py dump" | $R242 "umask 077; cat > $DUMP; head -c5 $DUMP | grep -q PGDMP || { echo 'dump failed'; rm -f $DUMP; exit 1; }"
  echo "dump: $DUMP"
fi
# restore into a throwaway staging database next to the live one, upsert, drop staging
$R242 "set -e; D=mikeos-$S-db; U=\$(grep ^POSTGRES_USER= /opt/mikeos-$S-cloud/db.env | cut -d= -f2)
  docker exec \$D psql -U \$U -d postgres -qc 'drop database if exists railway_stage' -c 'create database railway_stage'
  docker exec -i \$D pg_restore -U \$U -d railway_stage --no-owner --no-acl < $DUMP
  PW=\$(grep ^POSTGRES_PASSWORD= /opt/mikeos-$S-cloud/db.env | cut -d= -f2)
  docker run --rm --network deploy_default --env-file /opt/mikeos-$S-cloud/secrets.env \
    -e SOURCE_DATABASE_URL=postgresql://\$U:\$PW@\$D:5432/railway_stage \
    -v /opt/mikeos-$S-cloud/user_map.json:/user_map.json:ro mikeos-$S:latest \
    python3 ops/sync_from_railway.py --schema $SCHEMA --user-map /user_map.json $*
  docker exec \$D psql -U \$U -d postgres -qc 'drop database railway_stage'"

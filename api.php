<?php
/**
 * RezpharmaCDSS · Edge Knowledge API (v3.0 Final)
 * Queries the local 2.85M-DDI SQLite replica (kb/rezpharma_live.db).
 *
 * Policy & Privacy (machine-enforced):
 * • No PHI accepted or stored — stateless, read-only, no logs of payloads.
 * • CORS locked to rezpharmacdss.me origins.
 * • Rate limiting per hashed IP (raw IPs never persisted).
 * • Every response carries the educational-use policy banner.
 * • SQLite opened in query_only mode (immutable replica).
 */
declare(strict_types=1);
const POLICY_BANNER = 'RezpharmaCDSS is an educational and research implementation of a '
 . 'probabilistic clinical decision support architecture. Outputs are decision support '
 . 'only and are NOT medical advice; every recommendation must be verified by a qualified '
 . 'clinician before any patient-facing action.';
const PRIVACY_STATEMENT = 'No protected health information (PHI) is accepted, stored, or '
 . 'transmitted by this endpoint. Rate-limit counters store hashed IPs only. The knowledge '
 . 'replica is read-only and contains no patient data.';
const ALLOWED_ORIGINS = [
 'https://rezpharmacdss.me',
 'https://www.rezpharmacdss.me',
 'https://app.rezpharmacdss.me',
];
const MAX_DRUGS = 40;
const RATE_PER_MIN = 120;
const RATE_DIR = __DIR__ . '/.ratelimit';
const SCHEMA_VERSION = '3.0';
header('Content-Type: application/json; charset=utf-8');
header('X-CDSS-Policy: educational-research-only; no-PHI-retained');
header('Cache-Control: no-store');
/* ── CORS lock ─────────────────────────────────────────────────────────── */
$origin = $_SERVER['HTTP_ORIGIN'] ?? '';
if ($origin !== '') {
 if (in_array($origin, ALLOWED_ORIGINS, true)) {
 header('Access-Control-Allow-Origin: ' . $origin);
 header('Vary: Origin');
 } else {
 http_response_code(403);
 exit(json_encode(['error' => 'origin not allowed', 'policy' => POLICY_BANNER]));
 }
}
/* ── Rate limiting (hashed-IP, file bucket, flock-safe) ────────────────── */
function rate_limited(string $ip): bool
{
 if (!is_dir(RATE_DIR)) {
 @mkdir(RATE_DIR, 0700, true);
 @file_put_contents(RATE_DIR . '/.htaccess', "Require all denied\n");
 }
 $file = RATE_DIR . '/' . substr(hash('sha256', $ip), 0, 16) . '.json';
 $fp = @fopen($file, 'c+');
 if (!$fp) return false;
 flock($fp, LOCK_EX);
 $data = json_decode((string)stream_get_contents($fp), true);
 $window = intdiv(time(), 60);
 $count = (is_array($data) && ($data['w'] ?? null) === $window) ? (int)($data['c'] ?? 0) + 1 : 1;
 ftruncate($fp, 0);
 rewind($fp);
 fwrite($fp, json_encode(['w' => $window, 'c' => $count]));
 fflush($fp);
 flock($fp, LOCK_UN);
 fclose($fp);
 return $count > RATE_PER_MIN;
}
if (rate_limited($_SERVER['REMOTE_ADDR'] ?? 'unknown')) {
 http_response_code(429);
 exit(json_encode(['error' => 'rate-limited', 'policy' => POLICY_BANNER]));
}
/* ── Helpers ───────────────────────────────────────────────────────────── */
function sev_rank(string $sev): int
{
 return ['contraindicated' => 4, 'severe' => 3, 'moderate' => 2, 'mild' => 1, 'none' => 0]
 [strtolower($sev)] ?? 2;
}
function lr_fallback(string $sev): float
{
 return ['contraindicated' => 3.5, 'severe' => 3.2, 'moderate' => 2.1, 'mild' => 1.0]
 [strtolower($sev)] ?? 2.1;
}
function num($key, ?float $min, ?float $max): ?float
{
 if (!isset($_GET[$key]) || $_GET[$key] === '') return null;
 $v = filter_var($_GET[$key], FILTER_VALIDATE_FLOAT);
 if ($v === false) return null;
 if ($min !== null) $v = max($min, $v);
 if ($max !== null) $v = min($max, $v);
 return $v;
}
$SYNONYMS = [
 'asa' => 'Acetylsalicylic acid', 'aspirin' => 'Acetylsalicylic acid',
 'coumadin' => 'Warfarin', 'jantoven' => 'Warfarin', 'marevan' => 'Warfarin',
 'depakote' => 'Valproic Acid', 'valproate' => 'Valproic Acid', 'valparoate' => 'Valproic Acid',
 'neurontin' => 'Gabapentin', 'gabapentine' => 'Gabapentin',
 'tecfidera' => 'Dimethyl fumarate', 'dmf' => 'Dimethyl fumarate',
 'ocrevus' => 'Ocrelizumab', 'tysabri' => 'Natalizumab', 'gilenya' => 'Fingolimod',
 'cordarone' => 'Amiodarone', 'sotalol' => 'Sotalol', 'trazodone' => 'Trazodone',
 'haldol' => 'Haloperidol', 'zocor' => 'Simvastatin', 'lipitor' => 'Atorvastatin',
 'biaxin' => 'Clarithromycin',
];
// Hardcoded QT liability (mV) to prevent SQL errors if replica schema lacks the column
$QT_DICT = [
 'amiodarone' => 12, 'clarithromycin' => 8, 'sotalol' => 15, 'trazodone' => 5,
 'haloperidol' => 8, 'fingolimod' => 8, 'tacrolimus' => 4, 'cyclosporine' => 2,
 'quetiapine' => 6, 'ondansetron' => 4, 'citalopram' => 6, 'escitalopram' => 6,
 'fluoxetine' => 4, 'sertraline' => 2, 'venlafaxine' => 5, 'methadone' => 15,
];
/* ── Read-only connection to the replica ───────────────────────────────── */
$DB_PATH = __DIR__ . '/kb/rezpharma_live.db';
try {
 $pdo = new PDO('sqlite:' . $DB_PATH, null, null, [
 PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
 PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
 ]);
 $pdo->exec('PRAGMA query_only = ON');
} catch (Throwable $e) {
 http_response_code(500);
 exit(json_encode(['error' => 'KB unavailable', 'policy' => POLICY_BANNER]));
}
$mode = $_GET['mode'] ?? 'analyze';
/* ── ROUTE: health ─────────────────────────────────────────────────────── */
if ($mode === 'health') {
 $drugs = (int)$pdo->query('SELECT COUNT(*) FROM drugs')->fetchColumn();
 exit(json_encode([
 'status' => 'ok', 'schema_version' => SCHEMA_VERSION,
 'engine' => 'edge_replica', 'drugs' => $drugs,
 'replica_mb' => round((filesize($DB_PATH) ?: 0) / 1048576, 1),
 'policy' => POLICY_BANNER,
 ]));
}
/* ── ROUTE: policy ─────────────────────────────────────────────────────── */
if ($mode === 'policy') {
 exit(json_encode([
 'clinical_policy' => POLICY_BANNER,
 'privacy' => PRIVACY_STATEMENT,
 'rules' => [
 'phi_accepted' => false, 'stateless' => true,
 'read_only_kb' => true, 'rate_limit_per_min' => RATE_PER_MIN,
 ],
 ]));
}
/* ── ROUTE: search (autocomplete) ──────────────────────────────────────── */
if ($mode === 'search') {
 $q = strtolower(trim((string)($_GET['q'] ?? '')));
 if (strlen($q) < 2) exit(json_encode(['suggestions' => []]));
 $stmt = $pdo->prepare(
 'SELECT generic_name FROM drugs WHERE lower(generic_name) LIKE ? '
 . 'ORDER BY length(generic_name) LIMIT 12'
 );
 $stmt->execute(['%' . $q . '%']);
 exit(json_encode(['suggestions' => $stmt->fetchAll(PDO::FETCH_COLUMN)]));
}
/* ── ROUTE: analyze (default) ──────────────────────────────────────────── */
$raw_drugs = array_filter(array_map('trim', explode(',', (string)($_GET['drugs'] ?? ''))));
$raw_drugs = array_slice($raw_drugs, 0, MAX_DRUGS);
if (count($raw_drugs) < 2) {
 exit(json_encode([
 'interactions' => null, 'live' => false,
 'hint' => 'Need 2+ drugs', 'policy' => POLICY_BANNER,
 ]));
}
$clean = [];
foreach ($raw_drugs as $d) {
 $low = strtolower($d);
 $clean[] = $SYNONYMS[$low] ?? ucwords(preg_replace('/\s+/', ' ', $low));
}
$clean = array_values(array_unique($clean));
$low_clean = array_map('strtolower', $clean);
$in = implode(',', array_fill(0, count($low_clean), '?'));
$stmt = $pdo->prepare("SELECT drug_id, generic_name FROM drugs WHERE lower(generic_name) IN ($in)");
$stmt->execute($low_clean);
$ids = []; $names = []; $qt_liab = 0.0; $matched = [];
while ($r = $stmt->fetch()) {
 $ids[] = $r['drug_id'];
 $names[$r['drug_id']] = $r['generic_name'];
 $qt_liab += $QT_DICT[strtolower($r['generic_name'])] ?? 0.0;
 $matched[] = $r['generic_name'];
}
$unmatched = array_values(array_diff($clean, $matched));
/* M1: bidirectional DDI screen with dedup + provenance + log-LR */
$results = [];
if (count($ids) >= 2) {
 $idin = implode(',', array_fill(0, count($ids), '?'));
 $sql = "SELECT perpetrator_drug_id AS p, victim_drug_id AS v, mechanism, severity, log_lr
 FROM ddi_interactions
 WHERE (perpetrator_drug_id IN ($idin) AND victim_drug_id IN ($idin))
 LIMIT 5000";
 $st = $pdo->prepare($sql);
 
 // FIXED: PDO requires parameters for EVERY placeholder.
 // Since we have two identical IN lists, we need to pass $ids twice.
 $st->execute(array_merge($ids, $ids)); 
 $best = [];
 while ($r = $st->fetch()) {
 $key = $r['p'] < $r['v'] ? $r['p'] . '|' . $r['v'] : $r['v'] . '|' . $r['p'];
 $rank = sev_rank((string)$r['severity']);
 $lr = $r['log_lr'] !== null ? (float)$r['log_lr'] : lr_fallback((string)$r['severity']);
 
 // FIXED: Use consistent 'log_lr' key (not 'lr')
 if (!isset($best[$key]) || $rank > $best[$key]['rank']
 || ($rank === $best[$key]['rank'] && abs($lr) > abs($best[$key]['log_lr']))) {
 
 $best[$key] = [
 'perpetrator' => $names[$r['p']] ?? $r['p'],
 'victim' => $names[$r['v']] ?? $r['v'],
 'mechanism' => (string)$r['mechanism'],
 'severity' => ucfirst(strtolower((string)$r['severity'])),
 'log_lr' => round($lr, 2),
 'provenance' => 'm1:' . $r['p'] . ':' . $r['v'],
 'rank' => $rank,
 ];
 }
 }
 // FIXED: Sort by rank DESC, then by abs(log_lr) DESC
 usort($best, fn($a, $b) => [$b['rank'], abs($b['log_lr'])] <=> [$a['rank'], abs($a['log_lr'])]);
 $results = array_slice($best, 0, 50);
}
if (count($results) === 0) {
 $results[] = [
 'perpetrator' => 'Regimen', 'victim' => implode(' + ', $clean),
 'mechanism' => 'No clinically significant interaction detected.',
 'severity' => 'None', 'log_lr' => 0.0, 'provenance' => 'm1:null', 'rank' => 0,
 ];
}
/* Closed-loop conditioning: M1 QT liability × M3 potassium × M4 baseline QTc */
$k = num('k', 2.0, 8.0);
$qtc = num('qtc', 300.0, 600.0);
$egfr = num('egfr', 3.0, 200.0);
$qt = null;
$alerts = [];
if ($qt_liab > 0 && $k !== null && $qtc !== null) {
 $pot = $k < 3.5 ? 22.0 : ($k < 3.8 ? 8.0 : ($k > 5.2 ? 5.0 : 0.0));
 $eff = $qtc + $qt_liab + $pot;
 $p = 1.0 / (1.0 + exp(-($eff - 500.0) / 12.0));
 $qt = ['liability_mv' => round($qt_liab, 1), 'k_potentiation' => $pot,
 'effective_qtc' => round($eff, 0), 'p_tox' => round($p, 4)];
 if ($p > 0.05) {
 $alerts[] = [
 'harm_proposition' => 'QT prolongation / Torsades',
 'mechanism' => "eff QTc {$eff} ms · K+ {$k} · liability {$qt_liab} mv",
 'p_harm' => round($p, 4),
 'severity' => $p > 0.2 ? 'severe' : 'moderate',
 'provenance_refs' => ['m3:k', 'm4:qtc', 'm1:qt'],
 ];
 }
}
if ($egfr !== null && $egfr < 30) {
 $alerts[] = [
 'harm_proposition' => 'Renal accumulation / nephrotoxicity',
 'mechanism' => "eGFR {$egfr} mL/min → renally cleared drugs accumulate",
 'p_harm' => 0.30, 'severity' => 'severe', 'provenance_refs' => ['m3:renal'],
 ];
}
echo json_encode([
 'interactions' => $results,
 'interactions_found' => count($results),
 'drugs_analyzed' => count($clean),
 'unmatched_drugs' => $unmatched,
 'alerts' => $alerts,
 'qt' => $qt,
 'harm_propositions' => [],
 'live' => true,
 'source' => 'local_replica_2.85M',
 'schema_version' => SCHEMA_VERSION,
 'policy' => POLICY_BANNER,
]);


# project_delta_specs.md

## Project Delta – Product & Architecture Specification
**Version:** 2.4.1  
**Status:** Approved for Production  
**Last Updated:** 2026-07-29  

---

## 1. Executive Summary
Project Delta is a distributed, real-time anomaly detection and response platform designed for multi-cloud infrastructure monitoring. It ingests telemetry data from over 50,000 endpoints, applies streaming ML inference, and triggers automated mitigation workflows.

---

## 2. System Requirements

### 2.1 Hardware Minimums (per node)
- **CPU:** 16 vCPUs (AMD EPYC 7xx2 or Intel Xeon Gold equivalent)
- **RAM:** 64 GB DDR4 ECC
- **Storage:** 2 TB NVMe SSD (local temp), 10 TB HDD (cold tier)
- **Network:** 10 GbE with RDMA support

### 2.2 Software Dependencies
- **OS:** Ubuntu 22.04.5 LTS (kernel 5.15+) or RHEL 9.2
- **Container Runtime:** containerd 1.7+ (Kubernetes 1.28+)
- **Orchestration:** Kubernetes with Istio 1.22 service mesh
- **Monitoring:** Prometheus + Grafana (Alertmanager)

---

## 3. Database Technologies Used

| Component | Technology | Version | Purpose |
|-----------|------------|---------|---------|
| **Primary Operational Store** | PostgreSQL | 16.3 | Configuration, user roles, workflow state |
| **Time-Series Metrics** | TimescaleDB (extension) | 2.15 | 90-day rolling window telemetry |
| **High-Velocity Event Stream** | Apache Kafka | 3.7 | Event bus (topics partitioned by tenant) |
| **Cold Storage / Audit Logs** | MinIO (S3-compatible) | RELEASE.2026-06-15 | Immutable parquet files, 7-year retention |
| **Cache Layer** | Redis Enterprise | 7.2 | Session state, rate-limiting counters |
| **Graph Relationships** | Neo4j | 5.21 | Service dependency mapping and impact analysis |

---

## 4. Security Protocols & Encryption

### 4.1 Data-at-Rest Encryption
- **Database volumes:** AES-256-GCM (LUKS2 + dm-crypt)
- **Object storage (MinIO):** Server-side encryption with AES-256 and automatic key rotation (every 90 days)
- **Backup tapes:** RSA-2048 envelope encryption (wrapped AES-256 keys)

### 4.2 Data-in-Transit Encryption
- **mTLS:** Mandatory for all inter-service gRPC/REST calls (Istio + cert-manager, certs renewed every 24h)
- **Kafka:** TLS 1.3 with SCRAM-SHA-512 authentication
- **PostgreSQL:** SSL/TLS with `cert` client-auth mode (no plaintext fallback)

### 4.3 Authentication & Authorization
- **IAM:** OIDC-compliant (Okta/Azure AD) with JWT validation
- **RBAC:** 4 predefined roles (Admin, Engineer, Observer, Auditor)
- **Secrets Management:** HashiCorp Vault (transit engine for field-level encryption of PII fields)

### 4.4 Key Management
- **Master Key:** Stored in AWS KMS (us-east-1) with automatic rotation
- **Per-tenant keys:** Derived via HKDF-SHA256 from master key + tenant salt
- **HSM:** Optional FIPS 140-2 Level 3 HSM support (Thales Luna)

---

## 5. Feature List (MVP + Q3 Roadmap)

| Feature ID | Feature Name | Status | Description |
|------------|--------------|--------|-------------|
| DEL-001 | Real-time metric ingestion | ✅ Shipped | 1M events/sec via Kafka consumers |
| DEL-002 | Anomaly scoring (Isolation Forest) | ✅ Shipped | Per-tenant model retrained daily |
| DEL-003 | Alert routing to PagerDuty/Slack | ✅ Shipped | Severity-based escalation policies |
| DEL-004 | Audit trail immutable log | ✅ Shipped | Signed Merkle-tree hashes every 5 min |
| DEL-005 | Self-healing playbooks | 🚧 Beta | Kubernetes job auto-triggers on critical alerts |
| DEL-006 | Multi-region active-active failover | 🚧 In Dev | Planned for 2026-Q4 |
| DEL-007 | Natural language query interface | 📝 Design | LLM-powered metric exploration (GPT-6) |

---

## 6. API Specifications (Key Endpoints)

- `POST /api/v3/ingest/batch` – Accepts gzipped JSON payloads (max 10 MB)
- `GET /api/v3/anomalies/{tenant_id}?time_range=last_6h` – Returns scored anomalies
- `POST /api/v3/playbooks/execute/{playbook_id}` – Triggers a remediation workflow
- `DELETE /api/v3/audit/expire` – Manual log rotation (admin-only)

All APIs return standard JSON: `{"status":"ok","data":{...},"request_id":"uuid"}`

---

## 7. Performance SLOs (Service Level Objectives)

- **Ingestion p99 latency:** < 200 ms (from Kafka ack to TimescaleDB write)
- **Anomaly scoring p95:** < 500 ms per 1000 events
- **Dashboard query p99:** < 1.5 s (over 7-day window)
- **Failover RTO:** < 120 seconds (automatic primary-replica switch)
- **RPO:** 5 minutes (WAL shipping + MinIO versioning)

---

## 8. Deployment & CI/CD

- **Environments:** dev → staging → canary → production (10% → 50% → 100%)
- **Terraform:** IaC for AWS/GCP/Azure with state in S3 backend
- **GitOps:** ArgoCD syncs every 5 minutes from `main` branch
- **Image Registry:** ECR + GAR (signed with cosign)

---

## 9. Known Limitations & Tech Debt

- PostgreSQL connection pooling maxes at 500 concurrent; scaling via PgBouncer planned.
- ML models currently use CPU inference; GPU acceleration (CUDA 12) targeted for 2027-Q1.
- Audit log queries over 90 days require manual MinIO retrieval (no Athena/Presto yet).

---

## 10. Compliance & Certifications

- **SOC 2 Type II** (in-scope)
- **ISO 27001:2022**
- **GDPR / CCPA** (data erasure via `DELETE /api/v3/audit/user/{id}`)
- **FedRAMP Moderate** (planned for 2027)

---

*End of Specification*
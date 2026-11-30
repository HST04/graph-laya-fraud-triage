r"""
src/schemas/events.py
Real-Time Ingestion Event Schemas & Contracts for Payment Streams.

Operational Purpose:
    Defines the strongly-typed contracts for financial streaming events arriving
    from payment gateways, Kafka topics, and edge telemetry layers. Enforces
    validation on transaction monetary values, temporal sequencing, and payment rail
    identifiers before nodes and edges are ingested into the in-memory graph.

Mathematical & Complexity Foundations:
    - Validation Complexity: O(1) time and space complexity per ingested event via
      Pydantic v2 rust-accelerated core.
    - Temporal Consistency: Validates ISO-8601 timestamps $t_i \in \mathbb{R}^+$ to
      preserve chronological order in temporal cycle mining:
      $t(e_1) \le t(e_2) \le \dots \le t(e_k)$.
    - Conservation of Capital: Requires strictly positive transactional amounts
      ($a > 0$) to maintain valid non-zero edge weights in directional flow calculations.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field, field_validator


class PaymentRail(str, Enum):
    """
    Supported payment rails and settlement channels.

    Operational Context:
        Different payment rails present distinct settlement velocities, reversal
        protocols, and fraud topologies. For example, UPI and IMPS feature instantaneous
        finality (<5s), demanding sub-40ms inline triage to prevent immediate cash-out.
    """
    UPI = "UPI"          # Unified Payments Interface (Instant settlement)
    IMPS = "IMPS"        # Immediate Payment Service (Instant 24x7)
    NEFT = "NEFT"        # National Electronic Funds Transfer (Batch settlement)
    RTGS = "RTGS"        # Real Time Gross Settlement (High-value gross settlement)
    CARD = "CARD"        # Credit/Debit Card interchange network
    WIRE = "WIRE"        # SWIFT / Cross-border wire transfers
    ACH = "ACH"          # Automated Clearing House
    WALLET = "WALLET"    # Stored-value digital wallet transfer
    CRYPTO = "CRYPTO"    # On-chain / crypto asset transfer


class TransactionEvent(BaseModel):
    """
    Streaming Transaction Ingestion Contract.

    Operational Purpose:
        Represents a single directed monetary transfer between a source account and
        a target destination, accompanied by device and network telemetry.

    Complexity:
        - Time: O(1) parsing & validation.
        - Space: O(1) memory footprint per event.

    Attributes:
        event_id: Unique transaction event identifier (UUID or deterministic hash).
        timestamp: Event occurrence timestamp in UTC.
        source_account: Sender account identifier, wallet address, or VPA handle.
        target_account: Beneficiary account identifier, merchant handle, or VPA.
        amount: Transaction monetary amount (must be strictly positive).
        currency: ISO 4217 3-letter currency code (e.g., 'INR', 'USD', 'EUR').
        payment_rail: Payment rail over which the transaction executed.
        device_id: Client hardware fingerprint / IMEI / browser canvas hash (if available).
        ip_address: Client IP address from which the payment was initiated (if available).
        channel: Originating interface channel (e.g., MOBILE_APP, WEB, POS, API).
        metadata: Arbitrary supplemental telemetry (MCC code, user agent, geofence).
    """
    event_id: str = Field(
        ...,
        description="Unique event identifier (e.g. 'evt_88392109-bc01')."
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Event creation timestamp in UTC."
    )
    source_account: str = Field(
        ...,
        min_length=1,
        description="Source account, wallet ID, or UPI VPA handle."
    )
    target_account: str = Field(
        ...,
        min_length=1,
        description="Target destination account, merchant ID, or UPI VPA handle."
    )
    amount: float = Field(
        ...,
        gt=0.0,
        description="Monetary transaction amount. Must be strictly positive ($a > 0$)."
    )
    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
        description="ISO 4217 3-letter currency code (e.g., 'INR', 'USD')."
    )
    payment_rail: PaymentRail = Field(
        default=PaymentRail.UPI,
        description="Payment rail or settlement network."
    )
    device_id: Optional[str] = Field(
        default=None,
        description="Hardware fingerprint or device identifier."
    )
    ip_address: Optional[str] = Field(
        default=None,
        description="Originating client IP address."
    )
    channel: str = Field(
        default="MOBILE_APP",
        description="Channel through which payment originated (e.g. MOBILE_APP, WEB)."
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible key-value metadata dictionary for custom attributes."
    )

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, v: Any) -> str:
        """Normalizes currency string to uppercase ISO 4217 standard."""
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @field_validator("payment_rail", mode="before")
    @classmethod
    def parse_payment_rail(cls, v: Any) -> PaymentRail:
        """Parses case-insensitive strings into valid PaymentRail enum members."""
        if isinstance(v, str):
            try:
                return PaymentRail[v.strip().upper()]
            except KeyError:
                return PaymentRail(v.strip().upper())
        return v


class DeviceLoginEvent(BaseModel):
    """
    Client Device Association & Login Telemetry Event Contract.

    Operational Purpose:
        Captures hardware authentication and session establishment events. Maps
        bipartite connections between User/Account nodes and Device nodes ($AID \to DID$)
        to detect shared device fraud farms and credential stuffing syndicates.

    Complexity:
        - Time: O(1) parsing & validation.
        - Space: O(1) memory footprint per event.

    Attributes:
        event_id: Unique login event identifier.
        timestamp: Login occurrence timestamp in UTC.
        account_id: Account or user attempting authentication.
        device_id: Client device hardware fingerprint.
        ip_address: Connection source IP address.
        session_id: Ephemeral session identifier.
        os_version: Operating system and build number.
        connection_type: Network medium (e.g. 5G, 4G, WIFI, VPN, TOR).
        metadata: Extensible contextual telemetry.
    """
    event_id: str = Field(
        ...,
        description="Unique login event identifier."
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Login event occurrence timestamp in UTC."
    )
    account_id: str = Field(
        ...,
        min_length=1,
        description="Account or user attempting authentication."
    )
    device_id: str = Field(
        ...,
        min_length=1,
        description="Unique device hardware fingerprint or identifier."
    )
    ip_address: Optional[str] = Field(
        default=None,
        description="Connection IP address."
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Ephemeral web or mobile session identifier."
    )
    os_version: Optional[str] = Field(
        default=None,
        description="Client device operating system and version."
    )
    connection_type: Optional[str] = Field(
        default=None,
        description="Client connection medium (e.g. 5G, 4G, WIFI, VPN)."
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible key-value metadata dictionary."
    )

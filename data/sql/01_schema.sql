SET NAMES utf8mb4 COLLATE utf8mb4_0900_bin;
SET time_zone = '+00:00';

CREATE DATABASE IF NOT EXISTS `bank_analytics_db`
  CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

-- 02-analytics-tables.sql
CREATE TABLE `bank_analytics_db`.`analytics_payment` (
  `payment_record_id` BIGINT NOT NULL,
  `industry` VARCHAR(32) NULL,
  `source_lineage` JSON NULL,
  `source_revision` INT UNSIGNED NOT NULL,
  `loaded_at` DATETIME(3) NOT NULL,
  `platform_id` VARCHAR(64) NOT NULL,
  `merchant_id` VARCHAR(64) NULL,
  `pg_id` VARCHAR(64) NOT NULL,
  `payment_id` VARCHAR(100) NOT NULL,
  `order_id` VARCHAR(64) NOT NULL,
  `payment_amount` DECIMAL(19,0) NOT NULL,
  `cancel_amount` DECIMAL(19,0) NOT NULL,
  `payment_status` VARCHAR(20) NOT NULL,
  `payment_method` VARCHAR(32) NULL,
  `card_issuer` VARCHAR(32) NULL,
  `card_acquirer` VARCHAR(32) NULL,
  `card_type` VARCHAR(16) NULL,
  `card_owner_type` VARCHAR(16) NULL,
  `installment_months` INT UNSIGNED NULL,
  `is_interest_free` TINYINT(1) NULL,
  `interest_payer` VARCHAR(32) NULL,
  `card_amount_krw` DECIMAL(19,0) NULL,
  `use_card_point` TINYINT(1) NULL,
  `easy_pay_provider` VARCHAR(32) NULL,
  `easy_pay_funding_type` VARCHAR(16) NULL,
  `easy_pay_amount_krw` DECIMAL(19,0) NULL,
  `easy_pay_discount_amount_krw` DECIMAL(19,0) NULL,
  `payment_at` DATETIME(3) NOT NULL,
  `canceled_at` DATETIME(3) NULL,
  `payment_date` DATE NOT NULL,
  `service_completed_at` DATETIME(3) NULL,
  `is_synthetic` TINYINT(1) NULL,
  `source_dataset_id` VARCHAR(128) NULL,
  `order_revision` INT UNSIGNED NULL,
  PRIMARY KEY (`payment_record_id`),
  UNIQUE KEY `uk_analytics_payment_01` (`pg_id`, `payment_id`),
  KEY `idx_analytics_payment_01` (`platform_id`, `merchant_id`, `payment_date`),
  CONSTRAINT `chk_analytics_payment_01` CHECK (is_synthetic IN (0,1))
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

CREATE TABLE `bank_analytics_db`.`analytics_settlement` (
  `analytics_settlement_id` BIGINT NOT NULL AUTO_INCREMENT,
  `payout_id` BIGINT NOT NULL,
  `seller_settlement_item_id` BIGINT NOT NULL,
  `payment_record_id` BIGINT NULL,
  `platform_id` VARCHAR(64) NULL,
  `merchant_id` VARCHAR(64) NULL,
  `industry` VARCHAR(32) NULL,
  `recipient_type` VARCHAR(20) NULL,
  `contract_id` BIGINT NULL,
  `scheduled_amount` DECIMAL(19,0) NOT NULL,
  `paid_amount` DECIMAL(19,0) NOT NULL DEFAULT 0,
  `approved_at` DATETIME(3) NOT NULL,
  `scheduled_at` DATETIME(3) NOT NULL,
  `completed_at` DATETIME(3) NULL,
  `payout_status` VARCHAR(32) NOT NULL,
  `transfer_status` VARCHAR(16) NULL,
  `attempt_count` INT UNSIGNED NULL,
  `failure_reason` VARCHAR(500) NULL,
  `approval_mode` VARCHAR(16) NOT NULL,
  `loaded_at` DATETIME(3) NOT NULL,
  PRIMARY KEY (`analytics_settlement_id`),
  UNIQUE KEY `uk_analytics_settlement_01` (`payout_id`)
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

CREATE TABLE `bank_analytics_db`.`analytics_deposit` (
  `analytics_deposit_id` BIGINT NOT NULL AUTO_INCREMENT,
  `deposit_id` BIGINT NOT NULL,
  `platform_id` VARCHAR(64) NULL,
  `pg_id` VARCHAR(64) NOT NULL,
  `fund_account_id` BIGINT NOT NULL,
  `external_deposit_id` VARCHAR(100) NOT NULL,
  `bank_transaction_ref` VARCHAR(100) NOT NULL,
  `deposit_amount` DECIMAL(19,0) NOT NULL,
  `reserved_amount` DECIMAL(19,0) NOT NULL DEFAULT 0,
  `paid_amount` DECIMAL(19,0) NOT NULL DEFAULT 0,
  `returned_amount` DECIMAL(19,0) NOT NULL DEFAULT 0,
  `payment_count` BIGINT NULL,
  `deposit_status` VARCHAR(16) NOT NULL,
  `reconciliation_status` VARCHAR(16) NOT NULL,
  `deposited_at` DATETIME(3) NULL,
  `unsettled_amount` DECIMAL(19,0) NULL,
  `available_amount` DECIMAL(19,0) NULL,
  `loaded_at` DATETIME(3) NOT NULL,
  PRIMARY KEY (`analytics_deposit_id`),
  UNIQUE KEY `uk_analytics_deposit_01` (`deposit_id`),
  UNIQUE KEY `uk_analytics_deposit_02` (`bank_transaction_ref`)
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

CREATE TABLE `bank_analytics_db`.`analytics_merchant_daily` (
  `analytics_daily_id` BIGINT NOT NULL AUTO_INCREMENT,
  `merchant_id` VARCHAR(64) NOT NULL,
  `platform_id` VARCHAR(64) NOT NULL,
  `stat_date` DATE NOT NULL,
  `industry` VARCHAR(32) NULL,
  `gross_sales` DECIMAL(19,0) NOT NULL,
  `transaction_count` BIGINT NOT NULL DEFAULT 0,
  `cancel_amount` DECIMAL(19,0) NOT NULL,
  `cancel_count` BIGINT NOT NULL,
  `net_sales` DECIMAL(19,0) NOT NULL,
  `merchant_paid_amount` DECIMAL(19,0) NOT NULL,
  `platform_fee_amount` DECIMAL(19,0) NULL,
  `outstanding_amount` DECIMAL(19,0) NULL,
  `settlement_count` BIGINT NOT NULL,
  `delayed_count` BIGINT NULL,
  `exception_count` BIGINT NULL,
  `loaded_at` DATETIME(3) NOT NULL,
  PRIMARY KEY (`analytics_daily_id`),
  UNIQUE KEY `uk_analytics_merchant_daily_01` (`platform_id`, `merchant_id`, `stat_date`)
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

CREATE TABLE `bank_analytics_db`.`analytics_enterprise_report` (
  `report_id` BIGINT NOT NULL AUTO_INCREMENT,
  `merchant_id` VARCHAR(64) NOT NULL,
  `platform_id` VARCHAR(64) NOT NULL,
  `analysis_start_date` DATE NOT NULL,
  `analysis_end_date` DATE NOT NULL,
  `metrics_snapshot` JSON NOT NULL,
  `growth_analysis` TEXT NULL,
  `cashflow_analysis` TEXT NULL,
  `seasonality_analysis` TEXT NULL,
  `risk_analysis` TEXT NULL,
  `financial_insight` TEXT NULL,
  `model_version` VARCHAR(128) NOT NULL,
  `prompt_version` VARCHAR(64) NOT NULL,
  `data_as_of` DATETIME(3) NOT NULL,
  `generated_at` DATETIME(3) NOT NULL,
  `generation_key` CHAR(64) NOT NULL,
  PRIMARY KEY (`report_id`),
  UNIQUE KEY `uk_analytics_enterprise_report_01` (`generation_key`),
  KEY `idx_analytics_enterprise_report_01` (`platform_id`, `merchant_id`, `generated_at`),
  CONSTRAINT `chk_analytics_enterprise_report_01` CHECK (analysis_end_date>=analysis_start_date)
) ENGINE=InnoDB DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;

ALTER TABLE `bank_analytics_db`.`analytics_settlement`
  ADD CONSTRAINT `fk_analytics_settlement_0fd05a83` FOREIGN KEY (`payment_record_id`)
  REFERENCES `bank_analytics_db`.`analytics_payment` (`payment_record_id`);

ALTER DATABASE bank_analytics_db
CHARACTER SET utf8mb4
COLLATE utf8mb4_0900_bin;

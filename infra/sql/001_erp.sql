-- ERP side of the three-way match. Money is integer cents; unit prices are dollars * 10^4.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS erp;

CREATE TABLE erp.sites (site_id text PRIMARY KEY, name text NOT NULL, city text, state text,
                        tax_rate_bp int NOT NULL CHECK (tax_rate_bp BETWEEN 0 AND 2000));
CREATE TABLE erp.catalogue (sku_id text PRIMARY KEY, category text NOT NULL, family text NOT NULL,
                            description text NOT NULL, base_uom text NOT NULL, default_uom text NOT NULL,
                            base_price_e4 bigint NOT NULL CHECK (base_price_e4 > 0));
CREATE TABLE erp.catalogue_uoms (sku_id text REFERENCES erp.catalogue, uom text, base_qty int NOT NULL CHECK (base_qty > 0),
                                 PRIMARY KEY (sku_id, uom));
CREATE TABLE erp.vendors (vendor_id text PRIMARY KEY, name text NOT NULL UNIQUE, city text, state text, terms text,
                          categories text, created date, status text NOT NULL);
CREATE TABLE erp.vendor_items (vendor_id text REFERENCES erp.vendors, sku_id text REFERENCES erp.catalogue,
                               vendor_part text NOT NULL, PRIMARY KEY (vendor_id, sku_id));
CREATE TABLE erp.vendor_bank_accounts (vendor_id text REFERENCES erp.vendors, account_id text PRIMARY KEY,
                                       bank_name text, routing_number text, account_number text,
                                       valid_from date NOT NULL, valid_to date);
CREATE TABLE erp.purchase_orders (po_number text PRIMARY KEY, vendor_id text REFERENCES erp.vendors,
                                  site_id text REFERENCES erp.sites, po_date date NOT NULL, freight_terms text NOT NULL,
                                  freight_allowance_cents bigint NOT NULL, tax_exempt boolean NOT NULL, status text);
CREATE TABLE erp.po_lines (po_number text REFERENCES erp.purchase_orders, line_no int, sku_id text REFERENCES erp.catalogue,
                           uom text NOT NULL, qty int NOT NULL CHECK (qty > 0), unit_price_e4 bigint NOT NULL,
                           PRIMARY KEY (po_number, line_no));
CREATE TABLE erp.goods_receipts (grn_number text PRIMARY KEY, po_number text REFERENCES erp.purchase_orders,
                                 received_date date NOT NULL, site_id text REFERENCES erp.sites);
CREATE TABLE erp.grn_lines (grn_number text REFERENCES erp.goods_receipts, po_line_no int,
                            qty_received int NOT NULL CHECK (qty_received > 0), PRIMARY KEY (grn_number, po_line_no));
CREATE TABLE erp.payments (payment_id text PRIMARY KEY, vendor_id text REFERENCES erp.vendors, invoice_number text NOT NULL,
                           invoice_date date, amount_cents bigint NOT NULL, paid_date date,
                           account_id text REFERENCES erp.vendor_bank_accounts);
CREATE INDEX ON erp.po_lines (sku_id);
CREATE INDEX ON erp.goods_receipts (po_number);
CREATE INDEX ON erp.payments (vendor_id, invoice_number);
CREATE INDEX ON erp.purchase_orders (vendor_id, po_date);

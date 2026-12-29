data "oci_identity_availability_domains" "ads" {
  compartment_id = var.tenancy_ocid
}

data "oci_core_images" "ubuntu_arm64" {
  compartment_id           = var.compartment_ocid
  operating_system         = "Canonical Ubuntu"
  operating_system_version = "22.04"
  shape                    = "VM.Standard.A1.Flex"
  sort_by                  = "TIMECREATED"
  sort_order               = "DESC"
}

resource "oci_core_vcn" "olivesmart_vcn" {
  compartment_id = var.compartment_ocid
  cidr_blocks    = ["10.0.0.0/16"]
  display_name   = "olivesmart-vcn"
  dns_label      = "olivesmartvcn"
}

resource "oci_core_internet_gateway" "olivesmart_igw" {
  compartment_id = var.compartment_ocid
  vcn_id         = oci_core_vcn.olivesmart_vcn.id
  display_name   = "olivesmart-igw"
  enabled        = true
}

resource "oci_core_route_table" "olivesmart_rt" {
  compartment_id = var.compartment_ocid
  vcn_id         = oci_core_vcn.olivesmart_vcn.id
  display_name   = "olivesmart-public-rt"

  route_rules {
    destination       = "0.0.0.0/0"
    destination_type  = "CIDR_BLOCK"
    network_entity_id = oci_core_internet_gateway.olivesmart_igw.id
  }
}

resource "oci_core_security_list" "olivesmart_sl" {
  compartment_id = var.compartment_ocid
  vcn_id         = oci_core_vcn.olivesmart_vcn.id
  display_name   = "olivesmart-public-sl"

  egress_security_rules {
    destination = "0.0.0.0/0"
    protocol    = "all"
  }

  dynamic "ingress_security_rules" {
    for_each = [22, 80, 443, 3000, 3001, 3100, 3306, 5672, 8000, 8080, 9080, 9090, 15672, 50051]
    content {
      protocol = "6" # TCP
      source   = "0.0.0.0/0"
      tcp_options {
        min = ingress_security_rules.value
        max = ingress_security_rules.value
      }
    }
  }
}

resource "oci_core_subnet" "olivesmart_subnet" {
  compartment_id    = var.compartment_ocid
  vcn_id            = oci_core_vcn.olivesmart_vcn.id
  cidr_block        = "10.0.1.0/24"
  display_name      = "olivesmart-public-subnet"
  dns_label         = "olivesubnet"
  route_table_id    = oci_core_route_table.olivesmart_rt.id
  security_list_ids = [oci_core_security_list.olivesmart_sl.id]
}

resource "oci_core_instance" "olivesmart_vm" {
  availability_domain = data.oci_identity_availability_domains.ads.availability_domains[0].name
  compartment_id      = var.compartment_ocid
  display_name        = "olivesmart-microservices-vm"
  shape               = "VM.Standard.A1.Flex"

  shape_config {
    ocpus         = var.instance_ocpus
    memory_in_gbs = var.instance_memory_gb
  }

  create_vnic_details {
    subnet_id        = oci_core_subnet.olivesmart_subnet.id
    assign_public_ip = true
    display_name     = "olivesmart-vnic"
  }

  source_details {
    source_type             = "image"
    source_id               = data.oci_core_images.ubuntu_arm64.images[0].id
    boot_volume_size_in_gbs = var.boot_volume_size_gb
  }

  metadata = {
    ssh_authorized_keys = var.ssh_public_key
    user_data = base64encode(templatefile("${path.module}/cloud-init.yaml", {
      repo_url      = var.repo_url
      auth_user     = var.auth_user
      auth_password = var.auth_password
    }))
  }
}
